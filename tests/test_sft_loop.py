from hw4.sft import _optimizer_step


class FakeScaler:
    """Halves its scale on update when told the gradients overflowed (like torch's GradScaler)."""

    def __init__(self, overflow: list[bool]):
        self.scale, self.overflow = 65536.0, overflow

    def get_scale(self) -> float:
        return self.scale

    def is_enabled(self) -> bool:
        return True

    def step(self, optimizer) -> None:
        pass

    def update(self) -> None:
        if self.overflow.pop(0):
            self.scale /= 2


class Counter:
    def __init__(self):
        self.calls = 0

    def step(self) -> None:
        self.calls += 1

    def zero_grad(self, set_to_none: bool = True) -> None:
        pass


def test_skipped_steps_are_counted_and_do_not_advance_the_schedule():
    scaler, scheduler = FakeScaler([True, True, False, True]), Counter()
    state = {"skipped": 0, "skipped_in_row": 0}
    results = [_optimizer_step(Counter(), scaler, scheduler, state) for _ in range(4)]
    assert results == [False, False, True, False]
    assert state == {"skipped": 3, "skipped_in_row": 1}
    assert scheduler.calls == 1
