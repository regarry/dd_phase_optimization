"""Portable Slurm settings supplied locally, never copied from an account."""
import os
from pathlib import Path
import shlex
import sys


def load_local_env(path='.env'):
    """Populate unset DD_* variables from an optional gitignored .env file."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def settings():
    return dict(python=os.environ.get('DD_PYTHON', sys.executable),
                account=os.environ.get('DD_SLURM_ACCOUNT', ''),
                partition=os.environ.get('DD_SLURM_PARTITION', ''),
                qos=os.environ.get('DD_SLURM_QOS', ''),
                smoke_qos=os.environ.get('DD_SLURM_SMOKE_QOS', ''),
                gres=os.environ.get('DD_SLURM_GRES', 'gpu:2'),
                exclude=os.environ.get('DD_SLURM_EXCLUDE', ''),
                modules=os.environ.get('DD_MODULES', ''))


def directives(qos=None, gres=None):
    site = settings()
    lines = []
    for key, value in [('account', site['account']), ('partition', site['partition']),
                       ('qos', site['qos'] if qos is None else qos)]:
        if value:
            if not all(c.isalnum() or c in '_.:-' for c in value):
                raise ValueError('Invalid Slurm ' + key)
            lines.append('#SBATCH --' + key + '=' + value)
    selected_gres = site['gres'] if gres is None else gres
    if not all(c.isalnum() or c in '_.:-,' for c in selected_gres):
        raise ValueError('Invalid Slurm GRES')
    lines.append('#SBATCH --gres=' + selected_gres)
    if site['exclude']:
        if not all(c.isalnum() or c in '_.:-,[]' for c in site['exclude']):
            raise ValueError('Invalid Slurm exclude')
        lines.append('#SBATCH --exclude=' + site['exclude'])
    return '\n'.join(lines)


def module_setup():
    names = shlex.split(settings()['modules'])
    return '\n'.join('module load ' + shlex.quote(name) for name in names)
