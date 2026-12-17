"""API-key reader used by nn_agent.py.

nn_agent.py is published byte for byte (its SHA-256 is in the session record), and it imports read_key from a module
of this name. In the author's working folder that module is a longer script that is not part of
the paper. Only the function below is reproduced here, in its exact source text (by tools/make_public_copy.py).
"""
import sys


def read_key(env_file):
    """Return the API key from a file: the ANTHROPIC_API_KEY line of a dotenv-style file, or else the single bare
    Anthropic key (sk-ant-...) the file contains. Never prints it."""
    import os, re
    text = open(os.path.expanduser(env_file), encoding="utf-8").read()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if line.startswith("ANTHROPIC_API_KEY") and "=" in line:
            name, value = line.split("=", 1)
            if name.strip() == "ANTHROPIC_API_KEY":
                value = value.strip()
                if value[:1] in ("'", '"'):  # quoted: take what is inside the quotes
                    q = value[0]
                    value = value[1:].split(q, 1)[0]
                else:  # unquoted: a key has no spaces, so anything after whitespace (e.g. "# comment") is dropped
                    value = value.split()[0] if value.split() else ""
                if value:
                    return value
    keys = sorted(set(re.findall(r"sk-ant-[A-Za-z0-9_-]{20,}", text)))
    if len(keys) == 1:
        return keys[0]
    if len(keys) > 1:
        sys.exit(f"{env_file} holds {len(keys)} different keys; put the one to use on an ANTHROPIC_API_KEY= line")
    sys.exit(f"no Anthropic key found in {env_file}")
