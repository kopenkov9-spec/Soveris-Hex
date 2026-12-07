"""Body-frame tilt estimate from a three-axis gyro and accelerometer."""
import math
import numpy as np


class BodyIMU:
    def __init__(self):
        self.up = np.array([0., 0., 1.])
        self.gyro = np.zeros(3)

    def align_at_rest(self, specific_force):
        self.up = specific_force / np.linalg.norm(specific_force)
        self.gyro.fill(0.)

    def sample(self, gyro, specific_force, dt):
        """Gyro in rad/s, accelerometer specific force in m/s², both in body axes."""
        self.gyro = gyro
        speed = np.linalg.norm(gyro)
        predicted = self.up
        if speed > 1e-9:
            axis = gyro / speed
            angle = speed * dt
            c, s = math.cos(angle), math.sin(angle)
            # The world vertical rotates opposite to the body in body coordinates.
            predicted = c*self.up - s*np.cross(axis, self.up) + (1.-c)*axis*np.dot(axis, self.up)

        magnitude = np.linalg.norm(specific_force)
        trust = max(0., 1. - abs(magnitude/9.81 - 1.)/.20)
        if trust > 0.:
            gravity_up = specific_force / magnitude
            gain = -math.expm1(-dt/.75) * trust
            predicted = (1.-gain)*predicted + gain*gravity_up
        self.up = predicted / np.linalg.norm(predicted)

    def tilt_degrees(self):
        """Positive roll lowers the right side. Positive pitch raises the nose."""
        x,y,z = self.up
        return math.degrees(math.atan2(y,z)), math.degrees(math.atan2(x,math.hypot(y,z)))
