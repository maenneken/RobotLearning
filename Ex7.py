from scipy.spatial.transform import Rotation as R
import numpy as np
import robotic as ry


############### THIS NEEDS `pip install robotics==0.3.1.dev2` #################

# a helper method
def displayPcl(points, normals):
    C = ry.Config()
    C.addFrame('pcl') \
        .setPosition([0, 0, 1]) \
        .setPointCloud(points, [255, 0, 0])

    lines = np.concatenate((points, points + .02 * normals), axis=1).reshape(-1, 3)
    C.addFrame('normals') \
        .setPosition([0, 0, 1]) \
        .setLines(lines, [255, 0, 0])

    C.view(True, 'displayPcl method')

def vector_to_quaternion(approach_vector: np.ndarray) -> np.ndarray:
    # Normalize the direction vector
    z_axis = approach_vector / np.linalg.norm(approach_vector)

    # Pick a random vector to construct x-axis
    rand_vec = np.random.randn(3)
    x_axis = np.cross(z_axis, rand_vec)

    if np.linalg.norm(x_axis) < 1e-6:
        # If cross product failed (parallel), fallback
        x_axis = np.array([1.0, 0.0, 0.0])

    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    # Rotation matrix: columns = x, y, z axes
    rot_matrix = np.stack([x_axis, y_axis, z_axis], axis=1)

    # Convert rotation matrix to quaternion
    quat = R.from_matrix(rot_matrix).as_quat()  # (x, y, z, w)
    quat = np.roll(quat, 1)  # → (w, x, y, z)

    return quat

def exercise_a():
    ## todo:
    # download the shapenet data using
    #   mkdir shapenet
    #   cd shapenet
    #   curl -o models.zip https://tubcloud.tu-berlin.de/s/c2ASPgYCPT4wb34/download
    #   unzip models.zip
    # (or, if you downloaded into some other folder, create a shapenet symbolic link here)

    SG = ry.DataGen.ShapenetGrasps()
    SG.setOptions(verbose=0)
    SG.loadObject(shape=10)  # change to load other objects
    SG.setGraspPose([1., 0., 0., 1., 0., 0., 1.])
    C: ry.Config = SG.getConfig()
    C.view(True, 'This is the configuration view')

    pts = SG.getPointCloud()
    normals = SG.getPointNormals()
    print('point cloud size: ', pts.shape)
    displayPcl(pts, normals)

    # the object is represented in a convex decomposed way: a composition of many convex parts
    colls = C.getCollisions()
    total_violation = C.coll_totalViolation()
    print("Total penetration: ", total_violation)  # 0 means there are no collisions
    print("Collision pairs: ", colls)

    SG.setGraspPose(
        [.1, .0, 0., 1., 1., 0., 0.])  # quaternions are internally normalized.. this is a rotation by 90 degrees
    C: ry.Config = SG.getConfig()
    colls = C.getCollisions()
    total_violation = C.coll_totalViolation()
    print("Total penetration: ", total_violation)
    C.view(True, 'changed grasp pose\nnote: collisions are marked to the C OLLISION SHAPES')


def sample_grasp(SG: ry.DataGen.ShapenetGrasps,
                 point_cloud: np.ndarray,
                 point_normals: np.ndarray) -> np.ndarray:
    ### SOLUTION START ###

    idx = np.random.randint(len(point_cloud))
    pos_center = point_cloud[idx]
    normal = point_normals[idx]
    pos = pos_center
    num_coll = 1
    quat = vector_to_quaternion(-normal)
    quat /= np.linalg.norm(quat)
    while num_coll>0:

        pos -= 0.001 * normal



        pose = np.concatenate((pos, quat))

        SG.setGraspPose(pose)
        C = SG.getConfig()
        C.getCollisions()
        num_coll= C.coll_totalViolation()

    ### SOLUTION END ###

    return pose


ry.params_add({
    'physx/defaultFriction': 3.,  # reduce slip
})


def exercise_b():
    SG = ry.DataGen.ShapenetGrasps()
    SG.setOptions(verbose=1)  # verbose=2 will animate the evaluation/simulation, reduce to 1 or 0 for speed
    SG.loadObject(shape=3)
    C: ry.Config = SG.getConfig()

    pts = SG.getPointCloud()
    normals = SG.getPointNormals()

    num_grasp_samples = 20
    for i in range(num_grasp_samples):
        SG.resetObjectPose(0, rndOrientation=False)

        pose = sample_grasp(SG, pts, normals)
        print('candidate pose: ', pose)

        SG.setGraspPose(pose)
        C.view(True, 'this is the pose you set')

        scores = SG.evaluateGrasp().flatten()
        poses = SG.getEvalGripperPoses()
        print('scores: ', scores)
        print('poses: (relative to object, after each phase; should stay constant)\n', poses)
        print('valid grasp: ', np.min(scores) > 0.)
        C.view(True, 'see console for results of simulation')


if __name__ == '__main__':
    #exercise_a()
    exercise_b()
