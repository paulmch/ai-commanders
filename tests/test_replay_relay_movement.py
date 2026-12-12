"""Offline relay comparison invariants and the bundled replay input."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import replay_relay_movement as relay
from src.sim_types import ManeuverType


def test_bundled_input_has_the_required_frames_and_no_model_logs():
    data, fleet, commands = relay.read_match(relay.SOURCE)
    assert fleet.seed == 20261212
    assert commands[relay.START]
    assert len(data['sim_trace']) == relay.START + 1
    assert all(f['t'] == i and set(f['ships']) == set(relay.CAST)
               for i, f in enumerate(data['sim_trace']))
    assert 'assets' not in data
    assert {e['event_type'] for e in data['events']} == {
        'command_status', 'torpedo_launched', 'torpedo_impact', 'ship_destroyed'
    }


def test_recorded_orders_survive_reuse_across_forks():
    raw = dict(maneuver_type='PADLOCK', target_id='beta_2', start_time=510,
               duration=30, evade='dodge')
    cmd = relay.helm('recorded', 540, raw)
    assert (cmd.start_time, cmd.target_id, cmd.evade) == (540, 'beta_1', 'dodge')
    assert (raw['start_time'], raw['target_id']) == (510, 'beta_2')
    assert relay.decode_command(raw).maneuver_type == ManeuverType.PADLOCK


@pytest.mark.parametrize('case', relay.CASES)
def test_common_scoring_window(case):
    assert relay.helm(case, relay.RETURN, None) == relay.helm('relay', relay.RETURN, None)
    if case != 'recorded':
        order = relay.helm(case, relay.START, None)
        assert (order.throttle, order.duration, order.start_time) == (1, 30, relay.START)


@pytest.mark.parametrize('case', ['shallow', 'weave'])
def test_heading_changes_every_other_checkpoint(case):
    def heading(dt):
        return relay.helm(case, relay.START + dt, None).heading_direction

    assert heading(0) == heading(30) == heading(120)
    assert heading(0)['y'] > 0
    assert heading(0)['y'] == -heading(60)['y']
    assert heading(0)['x'] == heading(60)['x']
    assert sum(x*x for x in heading(0).values()) == pytest.approx(1)


def test_changes_only_the_dreadnought_helm():
    def ship():
        return SimpleNamespace(is_destroyed=False, is_dying=False, is_surrendered=False)

    sim = Mock(ships={sid: ship() for sid in relay.CAST})
    sim.ships['alpha_5'].is_dying = True
    raw = dict(maneuver_type='PADLOCK', start_time=relay.START, target_id='beta_1')
    inputs = {relay.START: [('alpha_1', raw), ('alpha_6', raw),
                            ('beta_1', {**raw, 'target_id': 'alpha_1'}),
                            ('alpha_2', {'type': 'example'})]}
    last = {}
    relay.replay_inputs(sim, inputs, relay.START, 'evade', last)
    assert last == {'alpha_1': raw}
    calls = [call.args for call in sim.inject_command.call_args_list]
    assert calls[0][0] == 'beta_1' and calls[0][1].target_id == 'alpha_1'
    assert calls[1] == ('alpha_2', {'type': 'example'})
    assert [(sid, cmd.maneuver_type) for sid, cmd in calls[2:]] == [
        (sid, ManeuverType.EVASIVE) for sid in relay.DREADS[:-1]
    ]


def test_event_comparison_checks_order_timing_and_identity():
    event = dict(timestamp=270, ship_id='beta_1', event_type='example',
                 data={'target_id': 'alpha_1'})
    other = {**event, 'timestamp': 282}
    assert relay.signature([event, other], 'example') == [
        (270, 'beta_1', 'alpha_1'), (282, 'beta_1', 'alpha_1')
    ]
    assert relay.signature([event, other], 'absent') == []
