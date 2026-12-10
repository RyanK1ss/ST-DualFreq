"""Model registry and historical checkpoint-I/O entry points."""
from importlib import import_module
from .checkpoint import load_model, save_model

_MODEL_FACTORY = {
    'ST_DualFreq': ('lib.models.st_dualfreq', 'ST_DualFreq'),
    'DSFNet_with_Static': ('lib.models.st_dualfreq', 'ST_DualFreq'),
    'DSFNet': ('lib.models.DSFNet', 'DSFNet'),
    'DSFNet_with_Dynamic': ('lib.models.DSFNet_with_Dynamic', 'DSFNet_with_Dynamic'),
}


def model_lib(model_chose):
    try:
        module_name, factory_name = _MODEL_FACTORY[model_chose]
    except KeyError:
        raise ValueError('Unknown model {!r}. Available: {}'.format(
            model_chose, ', '.join(_MODEL_FACTORY))) from None
    return getattr(import_module(module_name), factory_name)


def get_det_net(heads, model_name):
    return model_lib(model_name)(heads)
