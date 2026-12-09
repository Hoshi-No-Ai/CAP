import torch

def quaternion_to_rotation_matrix(quaternion):
    """
    Converts a (N, 4) quaternion to a (N, 3, 3) rotation matrix.
    """
    q = quaternion / quaternion.norm(dim=-1, keepdim=True)  # Normalize the quaternion
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Construct the rotation matrix
    R = torch.stack([
        1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw),
        2 * (qx * qy + qz * qw),     1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qx * qw),
        2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx ** 2 + qy ** 2)
    ], dim=-1).reshape(-1, 3, 3)

    return R

def pos_quat_to_homogeneous_matrix(pos, quat):
    """
    Converts (N, 3) position vectors and (N, 4) quaternions to (N, 4, 4) homogeneous transformation matrices.
    """
    N = pos.shape[0]
    # Convert quaternion to rotation matrix
    R = quaternion_to_rotation_matrix(quat)  # (N, 3, 3)

    # Construct the homogeneous transformation matrix
    T = torch.eye(4, device=pos.device).repeat(N, 1, 1)  # (N, 4, 4)
    T[:, :3, :3] = R  # Fill in the rotation matrix
    T[:, :3, 3] = pos  # Fill in the translation vector

    return T

def euler_zyx_to_quaternion(euler_angles):
    """
    Converts Euler angles to a quaternion. Assumes the Euler angles are in ZYX order, i.e., first a rotation around the Z-axis,
    then around the Y-axis, and finally around the X-axis.
    
    Inputs:
        euler_angles: A tensor of shape (B, 3), where each row contains (phi_x, phi_y, phi_z), corresponding to the Euler angles
                      (in radians).
    
    Outputs:
        A tensor of quaternions of shape (B, 4), where each quaternion is represented as (x, y, z, w).
    """
    
    # Extract each rotation angle
    phi_x = euler_angles[:, 0]  # Rotation angle around Z-axis
    phi_y = euler_angles[:, 1]  # Rotation angle around Y-axis
    phi_z = euler_angles[:, 2]  # Rotation angle around X-axis

    # Calculate the components of the quaternion for each rotation
    sin_x = torch.sin(phi_x / 2)
    cos_x = torch.cos(phi_x / 2)
    sin_y = torch.sin(phi_y / 2)
    cos_y = torch.cos(phi_y / 2)
    sin_z = torch.sin(phi_z / 2)
    cos_z = torch.cos(phi_z / 2)

    # Calculate the quaternion components, following the correct order q = q_z * q_y * q_x
    w = cos_x * cos_y * cos_z + sin_x * sin_y * sin_z
    x = sin_x * cos_y * cos_z - cos_x * sin_y * sin_z
    y = cos_x * sin_y * cos_z + sin_x * cos_y * sin_z
    z = cos_x * cos_y * sin_z - sin_x * sin_y * cos_z

    # Combine the results into a quaternion tensor, returning shape (B, 4)
    quaternion = torch.stack([x, y, z, w], dim=1)

    return quaternion

def euler_from_quaternion(quat_angle):
    """
    Convert a quaternion into euler angles (roll, pitch, yaw)
    roll is rotation around x in radians (counterclockwise)
    pitch is rotation around y in radians (counterclockwise)
    yaw is rotation around z in radians (counterclockwise)
    """
    x = quat_angle[:,0]; y = quat_angle[:,1]; z = quat_angle[:,2]; w = quat_angle[:,3]
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = torch.atan2(t0, t1)
    
    t2 = +2.0 * (w * y - z * x)
    t2 = torch.clip(t2, -1, 1)
    pitch_y = torch.asin(t2)
    
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = torch.atan2(t3, t4)
    
    return roll_x, pitch_y, yaw_z # in radians