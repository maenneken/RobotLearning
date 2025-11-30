#!/usr/bin/env python

# Install the 'robotic' package. This also requires a few Ubuntu packages (graphics lib dependencies).
#   See https://github.com/MarcToussaint/robotic/ for details.
# Install also gymnasium and stable_baselines3.

import robotic as ry
import gymnasium as gym
import numpy as np
import time

from requests.packages import target

print('ry version:', ry.__version__, ry.compiled())

from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import torch
print(torch.__version__)

class RoboticGym(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    tau_env = .05 #a gym environment step corresponds to 0.05 sec
    tau_sim = .01 #the underlying physics simulation is stepped with 0.01 sec (5 sim steps in each env step)
    time = 0.
    render_mode = 'human'

    viewSteps = False
    random_reset = False

    def __init__(self, time_limit, withArm, withEEcontrol, sim_verbose=0):
        self.time_limit = time_limit
        self.withEEcontrol = withEEcontrol

        # create/load the robotic configuration
        self.setup_config(withArm)
        self.q0 = self.C.getJointState()
        self.X0 = self.C.getFrameState()
        n = self.q0.size

        self.ee = self.C.getFrame('plate')
        self.box = self.C.getFrame('box')
        self.ee_p0 = self.ee.getPosition()

        # define the observation space (see also observation_fct())
        self.observation_space = gym.spaces.Box(-2., +2., shape=(2*n + 6,), dtype=np.float32)

        # define the action space
        action_scale = 5
        action_dim = (3 if self.withEEcontrol else n)
        self.action_space = gym.spaces.Box(-action_scale, +action_scale, shape=(action_dim,), dtype=np.float32)

        # create the underlying physics simulation (using PhysX from Nvidia)
        self.sim = ry.Simulation(self.C, ry.SimulationEngine.physx, verbose=sim_verbose)

    def __del__(self):
        del self.sim
        del self.C

    def setup_config(self, withArm):
        self.C = ry.Config()
        if withArm:
            self.C.addFile(ry.raiPath('scenarios/pandaSingle.g'))
            self.C.setJointState([.007], ['l_panda_finger_joint1']) #only cosmetics
            #the following makes it a LOT simpler
            self.C.setJointState([.0], ['l_panda_joint2'])
            self.C.setJointState([.7], ['l_panda_joint7'])
            gripper = 'l_gripper'
        else:
            self.C.addFile(ry.raiPath('scenarios/ballFinger.g'))
            self.C.addFrame('table', '', 'shape: ssBox, pose: [0 0. .6], size: [2.1, 2.1, .1, .02], color: [.3, .3, .3], friction: .5')
            self.C.getFrame('jointZ').setJoint(ry.JT.hingeZ, limits=[-3,3])
            self.C.getFrame('base').setPosition([.0, .0,1.])
            self.C.setJointState([0.,.3,0.])
            gripper = 'finger'

        box = self.C.addFrame('box') \
            .setShape(ry.ST.ssBox, size=[.1,.1,.1,.005]) .setColor([1,.5,0]) \
            .setPosition([.06,.35,.7]) \
            .setMass(.1) \
            .setAttribute('friction', .5)
        box.setPosition([.1,.1,.7]) # this is the initial position of the box - change manually to make harder

        self.C.addFrame('plate', gripper) \
            .setShape(ry.ST.ssBox, size=[.02,.2,.36,.005]) .setColor([.5,1,0]) \
            .setRelativePosition([0,0,-.16]) \
            .setAttribute('friction', .1)

        self.C.addFrame('target') \
            .setShape(ry.ST.marker, size=[.1]) .setColor([0,1,0]) \
            .setPosition([.3,.3,.7])

    def step(self, action):
        '''essential to implement gym.Env'''
        if self.withEEcontrol:
            self.step_eeDelta(action)
        else:
            self.step_qDelta(action)

        self.time += self.tau_env
        
        observation = self.observation_fct()
        reward = self.reward_fct()
        terminated = False
        truncated = (self.time >= self.time_limit) # terminated and truncated difference is super important
        info = {"no": "additional info"}
        return observation, reward, terminated, truncated, info
    
    def observation_fct(self):
        '''observations are joint pos/vel, and box pos/vel'''
        X, q, Xdot, qdot = self.sim.getState()
        box_pos = X[self.box.ID, :3]
        box_vel = Xdot[self.box.ID, 0]
        observation = np.concatenate((q, qdot, box_pos, box_vel), axis=0)
        return observation

    def reward_fct(self):
        '''the reward function'''
        #the following methods return the position difference between box and target (a 3D vector) and the negative distance between plate and box (1D scalar)
        targetDiff, _ = self.C.eval(ry.FS.positionDiff, ["box", "target"])
        negObjDistance, _ = self.C.eval(ry.FS.negDistance, ["plate", "box"])

        #use these to define a more meaningful reward
        r=np.linalg.norm(targetDiff) + np.linalg.norm(negObjDistance)
        if(np.linalg.norm(targetDiff) <0.1):
            r-=100
        return 1-r

    def step_qDelta(self, delta):
        '''sending deltas in joint space; where deltas have semantic of velocity'''
        # the sim needs to run at least with 100Hz (to properly simulate collisions)
        # that's why we have multiple sim steps for each env step
        sim_steps = int(self.tau_env/self.tau_sim)
        delta[-1] *= 5.
        for s in range(sim_steps):
            #the following converts the deltas to position references for the underlying sim PD controller
            q = self.sim.get_q()
            self.sim.step(q + self.tau_sim * delta, self.tau_sim, ry.ControlMode.position)
            if self.viewSteps:
                self.C.view()
                time.sleep(self.tau_sim)

    def step_eeDelta(self, delta):
        '''sending deltas in endeffector space - using just 4 Newton steps (via KOMO) to approximatly solve the IK'''
        sim_steps = int(self.tau_env/self.tau_sim)
        delta[-1] *= 5.

        dx, dy, dtheta = self.tau_sim * delta

        komo = ry.KOMO()
        komo.setConfig(self.C, False)
        komo.setTiming(1, 1, 1., 0)

        for s in range(sim_steps):
            # the ee position target
            pos = self.ee.getPosition() + np.array([dx, dy, 0.0])
            pos[2] = self.ee_p0[2] #constrain z to stay constant

            # the ee quaternion target (adding via Lie group log/exp)
            quat = self.ee.getQuaternion()
            w = ry.Quaternion().set(quat).getLog()
            w = [0., 0., w[2]+dtheta] #constrain rotation about x/y to stay zero
            quat = ry.Quaternion().setExp(w).asArr()

            komo.clearObjectives()
            komo.addControlObjective([], 0, 1e-1)
            komo.addObjective([], ry.FS.position, ['plate'], ry.OT.sos, [1e2], pos)
            komo.addObjective([], ry.FS.quaternion, ['plate'], ry.OT.sos, [1e2], quat)
            sol = ry.NLP_Solver(komo.nlp())
            sol.setOptions(stopInners=4, damping=1e-4, verbose=0)
            ret = sol.solve()
            # komo.view(True, f'sol{s}')

            self.sim.step(komo.getPath()[0], self.tau_sim, ry.ControlMode.position)
            if self.viewSteps:
                self.C.view()
                time.sleep(self.tau_sim)

    def reset(self, seed=None):
        '''essential to implement gym.Env'''
        super().reset(seed=seed)
        #self.random_reset= True
        X = self.X0.copy()
        if self.random_reset:
            # resetting the box position to a random initial position -- makes it MUCH harder
            X[self.box.ID, :2] += .3 * np.random.randn(2)

        # resetting the sim
        self.time = 0.
        self.sim.resetTime()
        self.sim.setState(X, self.q0)
        self.sim.resetSplineRef()

        observation = self.observation_fct()
        info = {"no": "additional info"}
        return observation, info
        
    def rollout(self, pi):
        '''helper to play and view a policy'''
        self.viewSteps=True #triggers display within the low level step functions
        obs, info = self.reset()
        t = 0
        R = 0
        while True:
            action = pi(obs, t)
            obs, reward, terminated, truncated, info = self.step(action)
            R += reward
            t += 1
            print("reward: ", reward)
            if terminated or truncated:
                break
        print('total return:', R)
        self.viewSteps=False #disables display within the low level step functions

    def render(self):
        '''also part of the gym.Env'''
        self.C.view(False, f'RoboticGym time {self.time} / {self.time_limit}')
        if self.render_mode == "rgb_array":
            return self.C.view_getRgb()

################################################################################

def exercise_a():
    '''manually define a better policy than this trivial pi, pushing the box to the target marker
    
    Note that this policy takes the time step t as input -- which is unusual and not the case for
    standard RL, but convenient when defining the policy by hand
    '''

    env = RoboticGym(time_limit=3.,
                     withArm=False,  #use robot arm instead of 'floating plate'
                     withEEcontrol=False, #use endeffector control instead of joint (when using arm, better set to True)
                    sim_verbose=0)  #verbosity of underlying sim - set to 2 once to see actual exploration during training

    def pi(obs, t):

        if t < 10:
            return  np.array([0.0, -1.0, 1.0])
        elif t <30:
            return np.array([1.0, 0.0, 0.0])
        elif t <40:
            return np.array([0.0, 1.0, 1.0])
        else:
            return  np.zeros(3)

    env.rollout(pi)
    env.C.view(True)

################################################################################

def exercise_b():
    '''define a better reward function -- the one implemented above is trivial
    
    Test this reward function with your manually defined policy from exercise_a'''
    pass

################################################################################

def exercise_c():
    '''use SAC from stable_baselines3 to train a policy
    
    several things to explore (see exercise sheet for specific instructions):
    -- alternative reward functions!
    -- alternative initial placement of the box
    -- using a robot arm instead of floating plate as manipulator (with or without endeffector control)
    -- randomized initial start state (placement of the box) in the 'reset' method
    -- alternative hyperparameters in the SAC method
    -- using the PPO instead of SAC
    '''

    env = RoboticGym(time_limit=3.,
                     withArm=True,  #use robot arm instead of 'floating plate'
                     withEEcontrol=True, #use endeffector control instead of joint (when using arm, better set to True)
                     sim_verbose=2)  #verbosity of underlying sim - set to 2 once to see actual exploration during training

    # this enables checkpoints (=saving the state of the policy in different intervals to check them later)
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path='./checkpoints_endeffectorActions/', name_prefix='rl_model')
    # this defines the SAC method, specifying a tensorboard/ path to log training curves
    # see: https://stable-baselines3.readthedocs.io/en/master/modules/sac.html for more parameters
    # call 'tensorboard --logdir tensorboard/' on console to view training curves
    #model = SAC("MlpPolicy", env, gamma=0.99, learning_rate=3e-3, verbose=1, tensorboard_log="./tensorboard/")
    model = PPO("MlpPolicy", env, gamma=0.99, learning_rate=3e-3, n_steps=1024, verbose=1, tensorboard_log="./tensorboard/")

    # this trains the model
    model.learn(total_timesteps=100_000, callback=checkpoint_callback)

    # you could load an earlier policy
    # model = SAC.load('./checkpoints_endeffectorActions/rl_model_199498_steps.zip', env=env)

    # display the finallytrained policy
    while True:
        pi = lambda obs, t : model.predict(obs, deterministic=True)[0] #change deterministic to False to see with noise
        env.rollout(pi)
        if env.C.view(True) == ord('q'):
            break

################################################################################

if __name__ == '__main__':
    #exercise_a()
    #exercise_b()
    exercise_c()

