from grain import sharding


def default_sharding(drop_remainder: bool = True):
    return sharding.ShardByJaxProcess(drop_remainder=drop_remainder)
