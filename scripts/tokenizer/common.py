import os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def path(*p):
    return os.path.join(ROOT, *p)


def load(name):
    with open(path("configs", name)) as f:
        return yaml.safe_load(f)


def languages():
    return load("languages.yaml")["languages"]


def pick_langs(langs=None):
    return langs.split(",") if langs else list(languages())
