import optax


def sgd_with_weight_decay(
    learning_rate: optax.ScalarOrSchedule,
    momentum: float | None = None,
    weight_decay: float = 0.0,
    nesterov: bool = False,
) -> optax.GradientTransformation:
    """SGD with coupled L2 weight decay, matching `torch.optim.SGD(weight_decay=...)`."""
    return optax.chain(
        optax.add_decayed_weights(weight_decay),
        optax.sgd(learning_rate=learning_rate, momentum=momentum, nesterov=nesterov),
    )
