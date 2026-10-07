"""Small YAML configuration loader; explicit CLI arguments override defaults."""
from collections.abc import Mapping
from pathlib import Path
import yaml


def config_defaults(document, phase):
    if not isinstance(document, Mapping):
        raise ValueError('Configuration must be a YAML mapping.')
    unexpected = set(document) - {'common', 'train', 'test'}
    if unexpected:
        raise ValueError(f'Unknown configuration sections: {sorted(unexpected)}')
    for section, values in document.items():
        if not isinstance(values, Mapping):
            raise ValueError(f'{section} must be a mapping.')
    return {**document.get('common', {}), **document.get(phase, {})}


def parse_config_args(parser, phase, argv=None):
    import argparse
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config')
    known, _ = probe.parse_known_args(argv)
    if known.config:
        try:
            document = yaml.safe_load(Path(known.config).read_text(encoding='utf-8'))
            defaults = config_defaults(document, phase)
            actions = {action.dest: action for action in parser._actions}
            for key, value in defaults.items():
                if key not in actions or key in {'help', 'config'}:
                    raise ValueError(f'Unknown {phase} option: {key}')
                action = actions[key]
                if value is None:
                    continue
                if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
                    if not isinstance(value, bool):
                        raise ValueError(f'{key} must be true or false.')
                elif action.type is not None:
                    value = action.type(value)
                if action.choices is not None and value not in action.choices:
                    raise ValueError(f'{key} must be one of {action.choices}.')
                defaults[key] = value
            parser.set_defaults(**defaults)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            parser.error(str(exc))
    return parser.parse_args(argv)
