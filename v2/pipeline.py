"""Compatibility facade for the V2 pipeline.

This module intentionally stays thin: concrete implementations now live in
separate modules (config/models/datasets/memory/losses/clustering/validation/training).
"""

from .clustering import *
from .config import *
from .datasets import *
from .losses import *
from .memory import *
from .models import *
from .training import *
from .utils import *
from .validation import *

from . import clustering, config, datasets, losses, memory, models, training, utils, validation

__all__ = []
__all__ += config.__all__
__all__ += utils.__all__
__all__ += models.__all__
__all__ += datasets.__all__
__all__ += memory.__all__
__all__ += losses.__all__
__all__ += clustering.__all__
__all__ += validation.__all__
__all__ += training.__all__
