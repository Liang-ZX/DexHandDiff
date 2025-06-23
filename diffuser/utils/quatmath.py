import numpy as np
from scipy.spatial.transform import Rotation as R


def euler2quat(euler):
    """ Convert Euler Angles to Quaternions.  See rotation.py for notes """
    euler = np.asarray(euler, dtype=np.float64)
    assert euler.shape[-1] == 3, "Invalid shape euler {}".format(euler)

    ai, aj, ak = euler[..., 2] / 2, -euler[..., 1] / 2, euler[..., 0] / 2
    si, sj, sk = np.sin(ai), np.sin(aj), np.sin(ak)
    ci, cj, ck = np.cos(ai), np.cos(aj), np.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    quat = np.empty(euler.shape[:-1] + (4,), dtype=np.float64)
    quat[..., 0] = cj * cc + sj * ss
    quat[..., 3] = cj * sc - sj * cs
    quat[..., 2] = -(cj * ss + sj * cc)
    quat[..., 1] = cj * cs - sj * sc
    return quat


def euler_angles_to_quaternion(angles):
    # angles: (3,), [roll, pitch, yaw]
    roll = angles[0] / 2
    pitch = angles[1] / 2
    yaw = angles[2] / 2

    cy = np.cos(yaw)
    sy = np.sin(yaw)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cr = np.cos(roll)
    sr = np.sin(roll)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return np.array([qw, qx, qy, qz])

def quaternion_multiply(q1, q2):
    # q1, q2: (4,), [qw, qx, qy, qz]
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2

    return np.array([w, x, y, z])

def quaternion_apply(q, v):
    # q: (4,), v: (3,)
    qw, qx, qy, qz = q
    vx, vy, vz = v

    # Compute cross products
    tx = 2 * (qy * vz - qz * vy)
    ty = 2 * (qz * vx - qx * vz)
    tz = 2 * (qx * vy - qy * vx)

    vpx = vx + qw * tx + qy * tz - qz * ty
    vpy = vy + qw * ty + qz * tx - qx * tz
    vpz = vz + qw * tz + qx * ty - qy * tx

    return np.array([vpx, vpy, vpz])

def compute_head_pos(obj_pos, obj_rot, objTxyz, objRxyz):
    # obj_pos: (3,)
    # obj_rot: (4,), quaternion [qw, qx, qy, qz]
    # OBJTx, OBJTy, OBJTz: scalars
    # OBJRx, OBJRy, OBJRz: scalars

    # Step 1: Compute the total position
    total_pos = obj_pos + objTxyz

    # Step 2: Compute the total rotation
    angles = objRxyz
    rotation_quat = euler_angles_to_quaternion(angles)
    obj_rot = euler_angles_to_quaternion(obj_rot)
    total_rot = quaternion_multiply(rotation_quat, obj_rot)

    # Step 3: Compute the head's world position
    head_local_pos = np.array([-0.2, 0, -0.04])
    rotated_head_local_pos = quaternion_apply(total_rot, head_local_pos)
    head_world_pos = total_pos + rotated_head_local_pos

    return head_world_pos


def calculate_tool_position(obj_pos, obj_rot, objTxyz, objRxyz):
    """
    Calculate the tool position in world coordinates

    Args:
        obj_pos: numpy array [3,] - initial object position
        obj_rot: numpy array [3,] - initial object rotation (euler angles)
        objTx, objTy, objTz: float - translational joint values
        objRx, objRy, objRz: float - rotational joint values

    Returns:
        tool_pos: numpy array [3,] - tool position in world coordinates
    """
    # Tool position in object frame (from XML)
    tool_local_pos = np.array([-0.2, 0, -0.04])

    # Initial object transformation matrix
    def euler_to_rotmat(euler):
        # Convert euler angles to rotation matrix (ZYX order)
        cx, cy, cz = np.cos(euler)
        sx, sy, sz = np.sin(euler)

        Rx = np.array([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]])

        Ry = np.array([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]])

        Rz = np.array([[cz, -sz, 0],
                       [sz, cz, 0],
                       [0, 0, 1]])

        return Rz @ Ry @ Rx

    # 基础位置和从关节获取的平移量
    base_pos = obj_pos  # 基础位置
    joint_translation = objTxyz  # 基于关节位置的附加平移量

    # 总的物体位置
    total_obj_pos = base_pos + joint_translation  # 总平移位置

    # 物体的基础旋转 (obj_rot_euler) 和从关节获取的附加旋转 (objRxyz)
    base_rotation = obj_rot  # 基础旋转
    joint_rotation = objRxyz  # 从关节获取的附加旋转

    # 将基础旋转和附加旋转分别转换为旋转矩阵
    base_rotation_matrix = R.from_euler('xyz', base_rotation).as_matrix()
    joint_rotation_matrix = R.from_euler('xyz', joint_rotation).as_matrix()

    # 计算总旋转矩阵
    # total_rotation_matrix = base_rotation_matrix @ joint_rotation_matrix

    # tool在物体坐标系下的局部位置
    tool_local_pos = np.array([-0.2, 0, -0.04])

    p2 = joint_rotation_matrix @ tool_local_pos + joint_translation
    p1 = base_rotation_matrix @ p2 + base_pos

    tool_pos = p1

    return tool_pos