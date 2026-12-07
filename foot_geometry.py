"""Traction studs in metres, relative to the pad centre in the tibia frame."""
import numpy as np


def make_studs():
    # Local +X follows the shin. Wrap three pairs around the rounded sole so
    # different studs bear load as the tibia pitches through the stride.
    across = np.array([0., 1., 0.])
    studs = []
    for angle in (-.15, .40, .95):
        normal = np.array([np.cos(angle), 0., -np.sin(angle)])
        along = np.cross(across, normal)
        corners = np.array([-across-along, across-along, across+along, -across+along])
        for side in (-1, 1):
            base = .020*normal + side*.014*across
            # Low, broad lugs share load with the rubber pad on rigid rock.
            tip = .029*normal + side*.020*across
            studs.append(np.vstack((base + .006*corners, tip + .004*corners)))
    return np.array(studs)


STUDS = make_studs()
# The two squares are wound inward when viewed along the outward normal.
FACES = np.array([(0,1,2),(0,2,3),(4,6,5),(4,7,6),
                  (0,4,5),(0,5,1),(1,5,6),(1,6,2),
                  (2,6,7),(2,7,3),(3,7,4),(3,4,0)])
