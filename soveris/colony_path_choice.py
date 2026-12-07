"""Trainable colony agent ranking sensor-map route candidates."""
from .hybrid_navigation import decision_spec


def path_choice_spec():
    spec=decision_spec()
    spec['name']='colony_path_choice'
    spec['description']='Learned route choice from map-derived distance, clearance, slope and failures'
    spec['formula']='Scores measured feasible route proposals; search does not choose the route'
    spec.update(ports=[['path_input',i] for i in range(32)],period=1,ttl=.18,
                group='navigation',external_clock=True)
    return spec
