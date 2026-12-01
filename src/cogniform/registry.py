"""Small filesystem registry for immutable, versioned judgment profiles."""
from __future__ import annotations
from pathlib import Path
import json

from .core import Judgment


class ProfileRegistry:
    def __init__(self, directory):
        self.directory = Path(directory)

    def publish(self, name: str, judgment: Judgment):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):
            raise ValueError('Profile name may contain only letters, numbers, dash, and underscore')
        self.directory.mkdir(parents=True, exist_ok=True)
        version = str(judgment.metadata.get('profile_version', '1'))
        path = self.directory / f'{name}-{version}-{judgment.profile_id}.json'
        if path.exists():
            if Judgment.load(path).profile_id != judgment.profile_id:
                raise ValueError('Registry collision')
            return path
        judgment.save(path)
        return path

    def versions(self, name: str):
        if not self.directory.exists(): return []
        result=[]
        for path in sorted(self.directory.glob(f'{name}-*.json')):
            try:
                profile=Judgment.load(path)
                result.append({'name':name,'version':profile.metadata.get('profile_version','1'),
                               'profile_id':profile.profile_id,'path':str(path),
                               'parent_profile_id':profile.metadata.get('parent_profile_id')})
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
        return result

    def load(self, name: str, *, version=None, profile_id=None):
        matches=self.versions(name)
        if version is not None: matches=[x for x in matches if x['version']==str(version)]
        if profile_id is not None: matches=[x for x in matches if x['profile_id']==profile_id]
        if len(matches)!=1:
            raise ValueError(f'Expected one matching profile, found {len(matches)}')
        return Judgment.load(matches[0]['path'])
