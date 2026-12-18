"""Run with python -m examples.plan_prefill from the source tree. CPU only."""

from async_moe.schedule import SlotPlanner


def main():
    planner = SlotPlanner(sources=4, experts=2, capacity=128)
    for source, counts in [(1, [24, 0]), (3, [40, 80]), (0, [0, 0]), (2, [70, 17])]:
        print(f"source {source} arrived with rows {counts}")
        planner.arrive(source, counts)
        while (slot := planner.take()) is not None:
            for part in slot.fragments:
                print(
                    f"  expert {part.expert} <- source {part.source}, {part.rows} rows at {part.dst}"
                )
            print(
                f"  {slot.rows} rows, {slot.occupied - slot.rows} padding, last use for {slot.last_for}"
            )
    assert planner.done


if __name__ == "__main__":
    main()
