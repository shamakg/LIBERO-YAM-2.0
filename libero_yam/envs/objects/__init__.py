"""Object registry. Individual object modules use @register_object from base_object.py."""
from libero_yam.envs.base_object import OBJECTS_DICT, register_object

# Import built-in objects so their @register_object decorators run at package import time.
from libero_yam.envs.objects import cube  # noqa: F401
from libero_yam.envs.objects import libero_object  # noqa: F401
from libero_yam.envs.objects import tape_object  # noqa: F401
from libero_yam.envs.objects import bowl_color_object  # noqa: F401
