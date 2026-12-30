"""Declare every Params field as a ROS 2 parameter and read it back."""

from rcl_interfaces.msg import ParameterDescriptor
from rclpy.exceptions import InvalidParameterTypeException

from .params import flatten_params, Params, params_from_flat


def declare_and_load(node) -> Params:
    """Declare '<section>.<field>' parameters with defaults, return Params."""
    values = {}
    for key, default in flatten_params(Params()).items():
        try:
            node.declare_parameter(key, default, ParameterDescriptor(description=key))
        except InvalidParameterTypeException as e:
            raise SystemExit(
                f'[PARAM] "{key}" in the YAML has the wrong type ({e}). Expected '
                f'{type(default).__name__}, default {default!r}. Floats need a decimal '
                f'point (1.0, not 1); gait codes are strings ("0x21010300").') from None
        values[key] = node.get_parameter(key).value
    return params_from_flat(values)
