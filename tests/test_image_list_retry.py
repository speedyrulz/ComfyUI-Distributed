"""An image-list item whose worker crashed or cannot be reached is done once more by another slot."""
import asyncio
import sys
import time
import types

import pytest
import torch

import test_image_list_master_runtime as base


# The scheduler on its own.

class Slots:
    """Fake slots: ``acts[(worker, index)]`` lists what each try of an item ends in; default is success."""

    def __init__(self, rt, acts):
        self.rt = rt
        self.acts = {key: list(value) if isinstance(value, list) else [value] for key, value in acts.items()}
        self.started, self.refused, self.cleaned, self.open = [], [], [], {}

    def gate(self, worker, index):
        """This item takes until its event is set."""
        self.open[worker, index] = asyncio.Event()
        return self.open[worker, index]

    async def dispatch(self, worker, index):
        await asyncio.sleep(0)
        act = (self.acts.get((worker, index)) or self.acts.get((worker, None)) or ["ok"])[0]
        if act == "refuse":
            self.refused.append((worker, index))
            raise self.rt.SlotGone(f"{worker} refused {index}", started=False)
        self.started.append((worker, index))
        return {"index": index, "act": act}

    async def wait_next(self, inflight):
        while True:
            await asyncio.sleep(0.001)
            for worker, handle in inflight.items():
                index = handle["index"]
                if (worker, index) in self.open and not self.open[worker, index].is_set():
                    continue
                if handle["act"] == "lose":
                    return worker, index, self.rt.SlotGone(f"{worker} lost {index}")
                return worker, index, f"{index} by {worker}"

    async def cleanup(self, worker, handle):
        self.cleaned.append(worker)

    def run(self, count, workers, takers=None):
        return asyncio.wait_for(self.rt.dynamic_schedule(
            count, workers, self.dispatch, self.wait_next, self.cleanup,
            takers=workers if takers is None else takers), 5)


@pytest.fixture
def rt():
    from image_list import runtime
    return runtime


def test_an_item_lost_in_flight_is_done_before_new_items(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose"})
        second = slots.gate("w2", 1)
        asyncio.get_running_loop().call_later(0.05, second.set)
        return slots, await slots.run(6, ["w1", "w2"])

    slots, results = asyncio.run(run())
    assert results == ["0 by w2"] + [f"{i} by w2" for i in range(1, 6)]
    assert slots.started == [("w1", 0)] + [("w2", i) for i in (1, 0, 2, 3, 4, 5)]


def test_an_item_lost_while_the_first_hand_offs_still_go_on(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose"})
        plain = slots.dispatch

        async def dispatch(worker, index):
            if worker == "w2":
                await asyncio.sleep(0.05)
            return await plain(worker, index)
        slots.dispatch = dispatch
        return slots, await slots.run(4, ["w1", "w2", "w3"])

    slots, results = asyncio.run(run())
    assert [result.split()[0] for result in results] == ["0", "1", "2", "3"]
    assert [worker for worker, _ in slots.started].count("w1") == 1


def test_an_idle_slot_wakes_up_for_a_lost_last_item(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose"})
        lost = slots.gate("w1", 0)
        asyncio.get_running_loop().call_later(0.05, lost.set)
        return slots, await slots.run(2, ["w1", "w2", "w3"])

    slots, results = asyncio.run(run())
    assert results[1] == "1 by w2" and results[0] in ("0 by w2", "0 by w3")


def test_an_item_lost_twice_ends_the_list(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose", ("w2", 0): "lose", ("w3", 0): "lose"})
        slots.gate("w3", 2)
        with pytest.raises(rt.SlotGone, match="w2 lost 0"):
            await slots.run(3, ["w1", "w2", "w3"])
        return slots

    slots = asyncio.run(run())
    assert sorted(slots.started).count(("w3", 0)) == 0
    assert slots.cleaned == ["w3"]


def test_two_lost_items_each_get_their_second_try(rt):
    slots = Slots(rt, {("w1", 0): "lose", ("w2", 1): "lose"})
    results = asyncio.run(slots.run(5, ["w1", "w2", "w3"]))
    assert results == [f"{i} by w3" for i in range(5)]


def test_a_lost_item_without_a_taker_ends_the_list(rt):
    slots = Slots(rt, {("w1", 0): "lose"})
    with pytest.raises(rt.SlotGone, match="w1 lost 0"):
        asyncio.run(slots.run(3, ["w1"]))
    assert slots.started == [("w1", 0)]


def test_a_cloud_slot_never_takes_a_started_item(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose"})
        busy = slots.gate("w2", 1)
        asyncio.get_running_loop().call_later(0.1, busy.set)
        results = await slots.run(3, ["w1", "w2", "cloud"], ["w1", "w2"])
        alone = Slots(rt, {("w1", 0): "lose"})
        with pytest.raises(rt.SlotGone):
            await alone.run(3, ["w1", "cloud"], ["w1"])
        return slots, results, alone

    slots, results, alone = asyncio.run(run())
    assert results == ["0 by w2", "1 by w2", "2 by cloud"]
    assert ("cloud", 0) not in slots.started + alone.started


def test_a_cloud_slot_does_not_get_a_started_item_from_a_worker_that_refused_it(rt):
    async def run():
        slots = Slots(rt, {("w1", 0): "lose", ("w2", 0): "refuse"})
        for worker, index, delay in (("w2", 1, 0.03), ("w3", 2, 0.1)):
            asyncio.get_running_loop().call_later(delay, slots.gate(worker, index).set)
        return slots, await slots.run(3, ["w1", "w2", "w3", "cloud"], ["w1", "w2", "w3"])

    slots, results = asyncio.run(run())
    assert slots.refused == [("w2", 0)]
    assert results == ["0 by w3", "1 by w2", "2 by w3"]


def test_an_item_that_never_started_is_not_a_try(rt):
    # Refused twice, then lost once, then refused again: still only its second try at the end.
    slots = Slots(rt, {("w1", 0): "refuse", ("w2", 0): "refuse", ("w3", 0): "lose", ("w4", 0): "refuse"})
    results = asyncio.run(slots.run(1, ["w1", "w2", "w3", "w4", "w5"]))
    assert results == ["0 by w5"]


def test_a_cloud_slot_takes_an_item_that_never_started(rt):
    slots = Slots(rt, {("w1", 0): "refuse"})
    results = asyncio.run(slots.run(1, ["w1", "cloud"], ["w1"]))
    assert results == ["0 by cloud"]


def test_a_list_nobody_accepts_ends(rt):
    slots = Slots(rt, {(worker, None): "refuse" for worker in ("w1", "w2", "w3")})
    with pytest.raises(rt.SlotGone, match="refused"):
        asyncio.run(slots.run(5, ["w1", "w2", "w3"]))
    assert [worker for worker, _ in slots.refused] == ["w1", "w2", "w3"]  # Each asked once.


@pytest.mark.parametrize("act", ["lose", "refuse"])
def test_without_takers_the_first_lost_slot_ends_the_list(rt, act):
    slots = Slots(rt, {("w1", 0): act})
    with pytest.raises(rt.SlotGone):
        asyncio.run(slots.run(4, ["w1", "w2"], ()))
    assert ("w2", 0) not in slots.started


# Which result of an item counts.

@pytest.fixture
def job(rt):
    context = rt.create_master_job("start", "end", base.graph(), [
        {"image": torch.zeros(1, 2, 2, 3), "index": 0, "values": {}}], ["w1"], "")
    rt.register_assignment(context, 0, "w1", "first")
    rt.release_assignment(context, 0)
    rt.register_assignment(context, 0, "w2", "second")
    yield rt, context
    rt.remove_master_job(context)


@pytest.mark.parametrize("order", [("first", "second"), ("second", "first")])
def test_the_first_result_of_an_item_counts(job, order):
    rt, context = job
    state = rt.get_master_job(context)
    images = {token: torch.full((1, 2, 2, 3), float(i)) for i, token in enumerate(order)}
    for token in order:
        rt.set_master_result(context, 0, token, {"image": images[token]})  # The second is no error either.
    assert state.results[0]["image"] is images[order[0]]
    assert state.delivered_tokens == {0: order[0]}
    assert state.expected_tokens == {0: "second"}


@pytest.mark.parametrize("collected", [False, True])
def test_a_late_result_does_not_come_back_after_the_item_was_collected(job, collected):
    rt, context = job
    state = rt.get_master_job(context)
    rt.set_master_result(context, 0, "second", {"image": torch.zeros(1, 2, 2, 3)})
    if collected:
        state.results.pop(0)
    rt.set_master_result(context, 0, "first", {"image": torch.ones(1, 2, 2, 3)})
    assert (0 in state.results) is not collected


def test_repeated_and_unknown_tokens_stay_errors(job):
    rt, context = job
    result = {"image": torch.zeros(1, 2, 2, 3)}
    with pytest.raises(ValueError, match="does not match"):
        rt.set_master_result(context, 0, "unknown", result)
    rt.set_master_result(context, 0, "first", result)
    with pytest.raises(ValueError, match="Duplicate"):
        rt.set_master_result(context, 0, "first", result)
    rt.set_master_result(context, 0, "second", result)
    with pytest.raises(ValueError, match="does not match"):
        rt.set_master_result(context, 0, "unknown", result)


def test_an_assigned_item_still_cannot_be_assigned_again(job):
    rt, context = job
    with pytest.raises(RuntimeError, match="already assigned"):
        rt.register_assignment(context, 0, "w3", "third")


# The hidden Start input.

@pytest.mark.parametrize("identity", [None, "sha256:" + "a" * 64])
def test_a_worker_prompt_has_no_retry_input(rt, identity):
    prompt = base.graph()
    prompt["start"]["inputs"]["image_list_retry"] = True
    region = rt.validate_image_list_regions(prompt)[0]
    sent = rt.build_worker_prompt(prompt, region, "token", "context", 0, "", item_identity=identity)
    assert "image_list_retry" not in sent["start"]["inputs"]
    assert prompt["start"]["inputs"]["image_list_retry"] is True


@pytest.mark.parametrize("retry", [True, False, None])
def test_the_setting_reaches_start(retry):
    from test_prompt_transform import pt
    prompt = base.graph()
    pt.apply_participant_overrides(prompt, "master", ["w1"], {"start": "run"}, "", False,
                                   pt.PromptIndex(prompt), retry=retry)
    assert prompt["start"]["inputs"].get("image_list_retry") is retry
    assert ("image_list_retry" in prompt["start"]["inputs"]) is (retry is not None)


# Whole lists.

class MaybeSent(RuntimeError):
    maybe_sent = True


SECONDS = 20  # The runtime's clock runs this much faster, so its 5 s limit takes 0.25 s.


class RetryTests(base.MasterRuntimeCase):
    def setUp(self):
        super().setUp()
        self.notes, self.cancelled, self.sent, self.background = [], [], [], []
        self.plan = {}  # (worker, index) -> the error its hand-off raises, or where its prompt is
        self.where = {}  # prompt id -> what the worker's queue says, None for no answer
        self.held = {}  # (worker, index) -> an attempt that sent nothing yet
        self.errors = {}  # prompt id -> what its worker's history reports
        self.finished = set()  # prompt ids
        self.kwargs = []
        self.on_send = None
        name = "_master_slot_tests"

        async def prompt_state(worker, prompt_id):
            return self.where.get(prompt_id, "gone")

        async def cancel_worker_prompt(worker, prompt_id):
            self.cancelled.append((worker["id"], prompt_id))
            return "interrupted"

        def run_in_background(coro):
            self.background.append(asyncio.ensure_future(coro))

        orchestration = sys.modules[name + ".api.orchestration"]
        for module, content in (
                ("worker_runs", dict(prompt_state=prompt_state, cancel_worker_prompt=cancel_worker_prompt,
                                     run_in_background=run_in_background)),
                ("run_notices", dict(note_job=lambda job, *notice: self.notes.append(notice)))):
            stub = types.SimpleNamespace(**content)
            sys.modules[f"{name}.api.orchestration.{module}"] = stub
            setattr(orchestration, module, stub)
        aiohttp = sys.modules["aiohttp"]
        aiohttp.ClientError = type("ClientError", (Exception,), {})
        aiohttp.ClientConnectionError = self.Down = type("ClientConnectionError", (aiohttp.ClientError,), {})
        self.rt.time = types.SimpleNamespace(monotonic=lambda: time.monotonic() * SECONDS)
        sys.modules[name + ".utils.config"].get_worker_timeout_seconds = lambda: 1

    def setup_list(self, *workers, count=2, master=False, **plan):
        self.workers += [{"id": worker, "type": "remote", "name": worker.upper()} for worker in workers]
        self.create(participates=master, count=count)
        self.plan.update({tuple(key.split("_")): value for key, value in plan.items()})

    async def run_list(self):
        try:
            result = await asyncio.wait_for(self.rt.run_image_list_job(self.context), 10)
        finally:
            await asyncio.gather(*self.background)
        return result[2]

    async def dispatch(self, worker, prompt, meta, **kwargs):
        inputs = prompt["end"]["inputs"]
        index = inputs["worker_item_index"]
        prompt_id = kwargs.get("prompt_id") or f"theirs-{len(self.sent)}"
        self.sent.append((worker["id"], index))
        self.kwargs.append(kwargs)
        self.tokens.append(inputs["worker_result_token"])
        key = (worker["id"], str(index))
        plan = self.plan.get(key, "done")
        if self.on_send:
            await self.on_send(*key)
        if isinstance(plan, Exception) and not getattr(plan, "maybe_sent", False):
            raise plan
        self.held[key] = (prompt_id, inputs["worker_result_token"],
                          self.rt.consume_worker_item(inputs["worker_result_token"]))
        if isinstance(plan, MaybeSent):
            self.where[prompt_id] = plan.args[0]
            raise plan
        if plan == "done":
            self.deliver(*key)
        elif plan == "error":
            self.errors[prompt_id] = "boom"
        else:
            self.where[prompt_id] = plan
        return prompt_id

    def deliver(self, worker, index, finish=True):
        prompt_id, token, item = self.held[worker, str(index)]
        self.rt.set_master_result(self.context, int(index), token, {
            "image": item["image"], "mask": item["mask"], "text": f"{index} by {worker}"})
        if finish:
            self.finished.add(prompt_id)

    def prompt_id(self, worker, index):
        return self.held[worker, str(index)][0]

    def get(self, url, **kwargs):
        prompt_id = url.rsplit("/", 1)[-1]
        if prompt_id in self.errors:
            return base.Response({prompt_id: {"status": {"status_str": "error", "messages": self.errors[prompt_id]}}})
        return super().get(url) if prompt_id in self.finished else base.Response({})

    async def until(self, ready):
        for _ in range(400):
            if ready():
                return
            await asyncio.sleep(0.01)
        self.fail("it never happened")

    def assert_clean(self):
        self.assertFalse(self.rt._WORKER_ITEMS)
        self.assertFalse(self.rt._MASTER_JOBS)

    # A lost worker.

    async def test_a_restarted_workers_item_is_rendered_again(self):
        self.setup_list("w1", "w2", count=4, w1_0="gone")
        self.assertEqual(await self.run_list(), [f"{i} by w2" for i in range(4)])
        self.assertEqual(self.sent.count(("w1", 0)), 1)
        self.assertEqual([worker for worker, _ in self.sent].count("w1"), 1)  # Left out from then on.
        self.assertEqual(len(set(self.tokens)), 5)
        self.assertEqual(self.notes, [
            ("w1", "retrying", "restarted, so its image is being rendered again on W2"),
            ("w1", "retried", "restarted; its image was rendered again on W2")])
        self.assertEqual(self.cancelled, [("w1", self.prompt_id("w1", 0))])  # It may be back with the prompt.
        self.assertEqual(self.state.finished_by, {index: "w2" for index in range(4)})
        self.assert_clean()

    async def test_a_silent_workers_item_is_rendered_again(self):
        self.setup_list("w1", "w2", w1_0=None)
        self.assertEqual(await self.run_list(), ["0 by w2", "1 by w2"])
        self.assertEqual(self.notes[0], (
            "w1", "retrying", "stopped answering, so its image is being rendered again on W2"))

    async def test_every_item_keeps_its_own_input(self):
        self.setup_list("w1", "w2", "w3", count=7, w1_0="gone", w3_2=None)
        images = [item["image"].clone() for item in self.items]
        result = await self.rt.run_image_list_job(self.context)
        self.assertTrue(all(torch.equal(*pair) for pair in zip(result[0], images)))

    async def test_the_master_finishes_the_list_of_a_lost_only_worker(self):
        self.setup_list("w1", count=3, master=True)
        self.plan = {("w1", str(index)): "gone" for index in range(3)}
        self.assertEqual(await self.run_list(), ["0", "1", "2"])
        self.assertEqual([len(self.sent), self.notes[-1]], [
            1, ("w1", "retried", "restarted; its image was rendered again on the master")])
        self.assert_clean()

    async def test_an_orchestrator_with_no_worker_left_fails(self):
        self.setup_list("w1", w1_0=None)
        with self.assertRaisesRegex(TimeoutError, "liveness timeout after 5.0s: w1/item 0"):
            await self.run_list()
        self.assertEqual(self.notes, [(
            "w1", "no_result",
            "stopped answering, and no other GPU of this list was free to render its image again")])
        self.assert_clean()

    async def test_a_second_lost_try_ends_the_list(self):
        self.setup_list("w1", "w2", "w3", count=3, w1_0="gone", w2_0="gone", w3_0="gone", w3_2="running")
        self.plan["w2", "1"] = "running"
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("w2", "1") in self.held)
        self.deliver("w2", 1)
        with self.assertRaisesRegex(TimeoutError, "w2 restarted while it had item 0"):
            await run
        self.assertEqual(self.notes[-1], ("w1", "no_result", "restarted, and the second try on W2 failed too"))
        self.assertNotIn(("w3", 0), self.sent)

    async def test_an_error_a_worker_reports_is_never_retried(self):
        self.setup_list("w1", "w2", w1_0="error", w2_1="running")
        with self.assertRaisesRegex(RuntimeError, "Worker w1 failed image-list item 0: boom"):
            await self.run_list()
        self.assertEqual(self.sent.count(("w2", 0)), 0)
        self.assertFalse(self.notes)

    async def test_an_error_of_the_second_try_ends_the_list(self):
        self.setup_list("w1", "w2", w1_0="gone", w2_0="error")
        with self.assertRaisesRegex(RuntimeError, "Worker w2 failed image-list item 0: boom"):
            await self.run_list()
        self.assertEqual(self.notes[-1], (
            "w1", "no_result", "restarted, and the image list failed before its image arrived"))

    async def test_a_worker_that_sent_its_item_before_it_was_lost_loses_nothing(self):
        self.setup_list("w1", "w2", count=3, w1_0="running", w2_1="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: len(self.held) == 2)
        self.deliver("w1", 0, finish=False)
        self.where[self.prompt_id("w1", 0)] = None
        await self.until(lambda: 2 in self.state.received_indexes)
        self.deliver("w2", 1)
        self.assertEqual((await run)[:2], ["0 by w1", "1 by w2"])
        self.assertEqual(self.sent.count(("w2", 0)), 0)
        self.assertFalse(self.notes)

    async def test_a_slow_worker_does_not_make_the_others_look_lost(self):
        """All checks of a round end together, so a slow one must not use up another worker's time."""
        self.setup_list("w1", "w2", w1_0="running", w2_1="running")

        class Slow(base.Response):
            async def __aenter__(self):
                await asyncio.sleep(0.4)  # 8 s of the runtime's clock
                raise asyncio.TimeoutError

        plain = self.get

        def get(url, **kwargs):
            if ("w2", "1") in self.held and url.endswith(self.prompt_id("w2", 1)):
                return Slow()
            return plain(url, **kwargs)

        self.get = get
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: self.state.earlier_tokens)
        self.assertEqual(set(self.state.earlier_tokens), {1})
        self.deliver("w1", 0)
        self.assertEqual(await run, ["0 by w1", "1 by w1"])

    # A late result of the first try.

    async def test_a_late_result_stops_the_second_try(self):
        self.setup_list("w1", "w2", count=3, w1_0=None, w2_0="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("w2", "0") in self.held)
        self.deliver("w1", 0)
        self.assertEqual(await run, ["0 by w1", "1 by w2", "2 by w2"])
        self.assertIn(("w2", self.prompt_id("w2", 0)), self.cancelled)
        self.assertEqual(self.state.finished_by, {0: "w1", 1: "w2", 2: "w2"})
        self.assertEqual(self.notes[-1], (
            "w1", "retried", "stopped answering for a while, but its image arrived after all"))
        self.assert_clean()

    async def test_a_late_result_is_used_before_the_second_try_begins(self):
        self.setup_list("w1", "w2", count=3, w1_0="gone", w2_1="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: self.state.earlier_tokens)
        self.deliver("w1", 0)
        self.deliver("w2", 1)
        self.assertEqual(await run, ["0 by w1", "1 by w2", "2 by w2"])
        self.assertNotIn(("w2", 0), self.sent)

    async def test_the_master_finishes_its_try_before_its_next_item(self):
        self.setup_list("w1", count=4, master=True, w1_1=None)
        self.local_delay = 0.01
        events, submit = [], self.slot_class().submit

        def recorded(slot, prompt, *args):
            index = prompt["end"]["inputs"]["worker_item_index"]
            events.append(("start", index))
            self.local_delay = 0.5 if index == 1 else 0.01
            task = submit(slot, prompt, *args)
            task.add_done_callback(lambda _: events.append(("end", index)))
            return task

        self.slot_class().submit = recorded
        # Items 0, 2 and 3 are short; the lost item 1 is the only one left when the master takes it.
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("start", 1) in events)
        self.items[1]["values"]["value_1"] = "the master's"
        self.deliver("w1", 1)
        await asyncio.sleep(0.1)
        self.assertFalse(run.done())
        self.assertEqual((await run)[1], "1 by w1")
        self.assertEqual(events[events.index(("start", 1)) + 1], ("end", 1))
        self.assertIn("arrived after all", self.notes[-1][2])
        self.assert_clean()

    async def test_the_master_takes_no_next_item_while_its_late_item_runs(self):
        self.setup_list("w1", "w2", count=5, master=True, w1_1=None, w2_2="running")
        self.local_delay = 0.01
        running, submit = [], self.slot_class().submit

        def recorded(slot, prompt, *args):
            self.assertFalse([task for task in running if not task.done()], "two items at once")
            index = prompt["end"]["inputs"]["worker_item_index"]
            # Item 0 lasts until w1 is lost, so items 3 and 4 still wait when the master redoes item 1.
            self.local_delay = {0: 0.8, 1: 0.5}.get(index, 0.01)
            running.append(submit(slot, prompt, *args))
            if index == 1:
                asyncio.get_running_loop().call_soon(self.deliver, "w1", 1)
            return running[-1]

        self.slot_class().submit = recorded
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: 4 in self.state.received_indexes)
        self.deliver("w2", 2)
        self.assertEqual(await run, ["0", "1 by w1", "2 by w2", "3", "4"])

    def slot_class(self):
        return sys.modules["_master_slot_tests.image_list.local_executor"].LocalExecutionSlot

    async def late_while_the_hand_off_fails(self, error):
        self.setup_list("w1", "w2", w1_0="gone", w2_0=error)

        async def on_send(worker, index):
            if (worker, index) == ("w2", "0"):
                self.deliver("w1", 0)

        self.on_send = on_send
        self.assertEqual(await self.run_list(), ["0 by w1", "1 by w2"])
        self.assertIn("arrived after all", self.notes[-1][2])
        self.assert_clean()

    async def test_a_late_result_survives_a_refused_second_try(self):
        await self.late_while_the_hand_off_fails(RuntimeError("refused"))

    async def test_a_late_result_survives_a_second_worker_that_is_down(self):
        await self.late_while_the_hand_off_fails(self.Down("down"))

    async def test_a_late_result_survives_a_second_worker_that_is_lost_too(self):
        self.setup_list("w1", "w2", "w3", count=3, w1_0="gone", w2_0="running", w3_0="running", w3_2="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("w2", "0") in self.held or ("w3", "0") in self.held)
        second = "w2" if ("w2", "0") in self.held else "w3"
        self.deliver("w1", 0)
        self.where[self.prompt_id(second, 0)] = "gone"
        await self.until(lambda: ("w3", "2") in self.held)
        self.deliver("w3", 2)
        self.assertEqual((await run)[0], "0 by w1")

    async def test_a_late_result_survives_an_error_seen_in_the_same_round(self):
        self.setup_list("w1", "w2", w1_0="gone", w2_0="error")
        plain = self.get

        def get(url, **kwargs):
            if ("w2", "0") in self.held and url.endswith(self.prompt_id("w2", 0)) and 0 not in self.state.received_indexes:
                self.deliver("w1", 0)
            return plain(url, **kwargs)

        self.get = get
        self.assertEqual(await self.run_list(), ["0 by w1", "1 by w2"])

    async def late_while_the_master_fails(self, error):
        self.setup_list("w1", count=2, master=True, w1_1="gone")
        plain = self.slot_class().submit

        def submit(slot, prompt, *args):
            if prompt["end"]["inputs"]["worker_item_index"] != 1:
                return plain(slot, prompt, *args)

            async def fail():
                self.deliver("w1", 1)
                await asyncio.sleep(0.3)
                raise error
            slot.tasks.append(asyncio.ensure_future(fail()))
            return slot.tasks[-1]

        self.slot_class().submit = submit
        return await self.run_list()

    async def test_a_late_result_survives_a_master_that_fails(self):
        self.assertEqual(await self.late_while_the_master_fails(RuntimeError("out of memory")), ["0", "1 by w1"])
        self.assert_clean()

    async def test_an_interrupt_on_the_master_beats_a_late_result(self):
        with self.assertRaises(self.rt.ImageListCancelledError):
            await self.late_while_the_master_fails(self.rt.ImageListCancelledError("stop"))
        self.assertEqual([code for _, code, _ in self.notes], ["retrying"])
        self.assert_clean()

    # A hand-off that did not reach the worker.

    async def test_a_worker_that_is_down_costs_no_try(self):
        """Item 0 is lost on w1, w2 is down for it, w3 does it."""
        self.setup_list("w1", "w2", "w3", count=3, w1_0="gone", w2_1="running", w3_2="running")
        self.plan["w2", "0"] = self.Down("down")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: self.state.earlier_tokens and len(self.held) == 3)
        self.deliver("w2", 1)
        await self.until(lambda: ("w2", 0) in self.sent)
        self.deliver("w3", 2)
        self.assertEqual(await run, ["0 by w3", "1 by w2", "2 by w3"])
        self.assertIn(("w2", "send_failed", "could not be reached, so it got no more images of this list"),
                      self.notes)
        self.assertEqual(self.notes[-1], ("w1", "retried", "restarted; its image was rendered again on W3"))
        self.assert_clean()

    async def test_a_list_whose_workers_are_all_down_ends(self):
        self.setup_list("w1", "w2", w1_0=self.Down("down"), w2_1=self.Down("down"))
        with self.assertRaisesRegex(TimeoutError, "could not be reached"):
            await self.run_list()
        self.assertEqual(self.sent, [("w1", 0), ("w2", 1)])
        self.assertEqual({code for _, code, _ in self.notes}, {"send_failed"})
        self.assert_clean()

    async def test_an_upload_a_tunnel_answers_for_its_lost_worker(self):
        self.setup_list("w1", "w2")
        plain, statuses = self.post, [502]

        def post(url, **kwargs):
            if url.endswith("/item") and statuses:
                response = base.Response({})
                response.status = statuses.pop()
                return response
            return plain(url, **kwargs)

        self.post = post
        self.assertEqual(await self.run_list(), ["0 by w2", "1 by w2"])
        self.assertEqual(self.notes[0][:2], ("w1", "send_failed"))

    async def test_an_upload_the_worker_refuses_fails_the_list(self):
        self.setup_list("w1", "w2")
        for status in (400, 500):
            with self.subTest(status=status):
                self.create(participates=False, count=2)

                def post(url, **kwargs):
                    response = base.Response({})
                    response.status = status
                    return response

                self.post = post
                with self.assertRaisesRegex(RuntimeError, f"rejected image-list item 0: HTTP {status}"):
                    await self.run_list()

    async def test_a_worker_missing_from_the_recheck_is_left_out(self):
        self.setup_list("w1", "w2")
        self.state.original_prompt["end"]["inputs"]["transfer_format"] = "png"
        self.preflight.side_effect = lambda workers, **kw: {
            worker["id"]: True for worker in workers if len(workers) > 1 or worker["id"] == "w2"}
        self.assertEqual(await self.run_list(), ["0 by w2", "1 by w2"])

    async def test_a_media_sync_that_takes_too_long_fails_the_list(self):
        self.setup_list("w1", "w2")
        self.rt.MEDIA_SYNC_TIMEOUT_SECONDS = 0.01
        sys.modules["_master_slot_tests.api.orchestration.media_sync"].sync_worker_media = (
            lambda *args, **kwargs: asyncio.sleep(1))
        with self.assertRaisesRegex(RuntimeError, "Sending media files to image-list worker w1 took too long"):
            await self.run_list()
        self.assertFalse(self.sent)

    # A hand-off that may have reached the worker.

    async def test_an_unconfirmed_prompt_that_arrived_is_waited_for(self):
        self.setup_list("w1", "w2", w1_0=MaybeSent("running"))
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("w1", "0") in self.held and 1 in self.state.received_indexes)
        await asyncio.sleep(0.4)  # Longer than the limit for a silent worker.
        self.deliver("w1", 0)
        self.assertEqual(await run, ["0 by w1", "1 by w2"])
        self.assertFalse(self.notes)

    async def test_an_unconfirmed_prompt_that_did_not_arrive_uses_the_one_retry(self):
        for where in ("gone", None):
            with self.subTest(where=where):
                self.setUp()
                self.setup_list("w1", "w2", w1_0=MaybeSent(where))
                self.assertEqual(await self.run_list(), ["0 by w2", "1 by w2"])

    # The setting.

    async def test_the_setting_chooses_who_makes_the_prompt_id(self):
        for start, config, own in ((True, False, True), (False, True, False), (None, False, False),
                                   (None, True, True), (None, None, True)):
            with self.subTest(start=start, config=config):
                self.setUp()
                self.setup_list("w1")
                if start is not None:
                    self.state.original_prompt["start"]["inputs"]["image_list_retry"] = start
                if config is not None:
                    self.config["settings"]["retry_failed_work"] = config
                await self.run_list()
                ids = [kwargs["prompt_id"] for kwargs in self.kwargs]
                self.assertEqual(len(set(ids)) == 2 and None not in ids, own)

    async def test_off_a_lost_worker_ends_the_list(self):
        self.config["settings"]["retry_failed_work"] = False
        for where, reason in (("gone", "restarted"), (None, "stopped answering")):
            with self.subTest(where=where):
                self.setup_list("w1", "w2", w1_0=where)
                self.notes.clear()
                with self.assertRaises(TimeoutError):
                    await self.run_list()
                self.assertNotIn(("w2", 0), self.sent)
                self.assertEqual(self.notes, [("w1", "no_result", f"{reason}, so the image list failed")])
                self.workers.clear()

    async def test_off_a_failed_hand_off_ends_the_list(self):
        self.config["settings"]["retry_failed_work"] = False
        for error in (self.Down("down"), MaybeSent("running")):
            with self.subTest(error=error):
                self.setup_list("w1", "w2", w1_0=error)
                with self.assertRaises((TimeoutError, MaybeSent)):
                    await self.run_list()
                self.assertNotIn(("w2", 0), self.sent)
                self.workers.clear()
        self.assertEqual(self.notes, [("w1", "send_failed", "could not be reached, so the image list failed")])

    # A worker held by an upscale.

    async def test_a_participating_master_takes_a_parked_item_back(self):
        self.setup_list("w1", count=3, master=True)
        self.plan["w1", "1"] = "parked"
        self.assertEqual(await self.run_list(), ["0", "1", "2"])
        self.assertEqual(self.cancelled, [("w1", self.prompt_id("w1", 1))])
        self.assertEqual(self.sent, [("w1", 1)])
        self.assertFalse(self.notes)
        self.assert_clean()

    async def test_an_orchestrators_parked_item_waits(self):
        self.setup_list("w1", "w2", w1_0="parked")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: ("w1", "0") in self.held)
        await asyncio.sleep(0.5)
        self.assertFalse(self.cancelled)
        self.deliver("w1", 0)
        self.assertEqual(await run, ["0 by w1", "1 by w2"])

    async def test_off_a_parked_item_waits(self):
        self.config["settings"]["retry_failed_work"] = False
        self.setup_list("w1", count=2, master=True, w1_1="parked")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: 0 in self.state.received_indexes)
        await asyncio.sleep(0.5)
        self.assertFalse(run.done() or self.cancelled)
        self.deliver("w1", 1)
        self.assertEqual(await run, ["0", "1 by w1"])

    async def test_a_parked_second_try_moves_on_and_is_no_try(self):
        self.setup_list("w1", "w2", "w3", count=3, w1_0="gone", w2_0="parked", w3_2="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: self.cancelled)
        self.deliver("w3", 2)
        self.assertEqual(await run, ["0 by w3", "1 by w2", "2 by w3"])
        self.assertEqual(self.notes[-1], ("w1", "retried", "restarted; its image was rendered again on W3"))

    async def test_a_parked_second_try_without_another_worker_ends_the_list(self):
        self.setup_list("w1", "w2", w1_0="gone", w2_0="parked")
        with self.assertRaisesRegex(TimeoutError, "held by an upscale"):
            await self.run_list()
        self.assertEqual(self.notes[-1], (
            "w1", "no_result", "restarted, and no other GPU of this list was free to render its image again"))

    async def test_a_result_of_a_try_that_was_taken_back_counts(self):
        """Its cancel came too late, and it is neither the first try nor the one the panel names."""
        self.setup_list("w1", "w2", "w3", count=3, w1_0="gone", w2_0="parked", w3_2="running")
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: self.cancelled)
        self.deliver("w2", 0)
        self.deliver("w3", 2)
        self.assertEqual(await run, ["0 by w2", "1 by w2", "2 by w3"])
        self.assertNotIn(("w3", 0), self.sent)
        self.assertEqual(self.state.finished_by, {0: "w2", 1: "w2", 2: "w3"})

    # Interrupt.

    async def test_an_interrupt_during_the_second_try_starts_nothing(self):
        self.setup_list("w1", "w2", "w3", count=2, w1_0="gone")
        self.plan.update({(worker, "0"): "running" for worker in ("w2", "w3")})
        run = asyncio.ensure_future(self.run_list())
        await self.until(lambda: len(self.sent) == 3)
        self.interrupted = True
        with self.assertRaises(self.rt.ImageListCancelledError):
            await run
        self.assertEqual(len(self.sent), 3)
        self.assertEqual([code for _, code, _ in self.notes], ["retrying"])
        self.assert_clean()

    async def test_an_interrupt_during_the_second_hand_off_starts_nothing(self):
        self.setup_list("w1", "w2", w1_0="gone")
        self.rt.SUBMISSION_CANCEL_GRACE_SECONDS = 0.02

        async def on_send(worker, index):
            if (worker, index) == ("w2", "0"):
                self.interrupted = True
                await asyncio.sleep(60)

        self.on_send = on_send
        with self.assertRaises(self.rt.ImageListCancelledError):
            await self.run_list()
        self.assertEqual([code for _, code, _ in self.notes], ["retrying"])
        self.assert_clean()
