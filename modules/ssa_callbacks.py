"""Training callbacks extracted from the original SSA experiment schedule."""
from ultralytics.utils.torch_utils import de_parallel
from .ssa_assigner import install


def enable_ssa(model, strength=0.5, start_epoch=5, ramp_epochs=10):
    """Call once before model.train(). Epochs 1-5 disabled; epoch 15 fully active."""
    if not 0 <= strength <= 0.5 or start_epoch < 0 or ramp_epochs < 1:
        raise ValueError("Invalid SSA settings")
    state = {"criterion": None, "original": None}

    def detach(*args):
        if state["criterion"] is not None:
            state["criterion"].assigner = state["original"]
            state.update(criterion=None, original=None)

    def epoch_start(trainer):
        detach()
        criterion, original, custom = install(de_parallel(trainer.model), strength)
        custom.progress = max(0., min(1., (int(trainer.epoch) + 1 - start_epoch) / ramp_epochs))
        state.update(criterion=criterion, original=original)

    model.add_callback("on_train_epoch_start", epoch_start)
    model.add_callback("on_train_epoch_end", detach)
    model.add_callback("on_train_end", detach)
    return detach
