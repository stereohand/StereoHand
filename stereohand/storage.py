import os
import configparser
from functools import lru_cache
from pathlib import Path


@lru_cache(8)
def client(remote):
    import boto3
    from botocore.config import Config

    cfg = configparser.RawConfigParser()
    cfg.read(os.environ["STEREOHAND_STORAGE_CONFIG"])
    v = cfg[remote]
    return boto3.client(
        "s3",
        endpoint_url=v["endpoint"],
        aws_access_key_id=v["access_key_id"],
        aws_secret_access_key=v["secret_access_key"],
        config=Config(retries={"max_attempts": 5}, s3={"addressing_style": "path"}),
    )


def read(path):
    if ":" not in path:
        return Path(path).read_bytes()
    r, s = path.split(":", 1)
    b, k = s.lstrip("/").split("/", 1)
    return client(r).get_object(Bucket=b, Key=k)["Body"].read()
