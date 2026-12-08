import unittest

import held_pulse


class HeldPulseTest(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        held = {key: False for key in held_pulse.KEYS}
        for states in ([0] * 7, [1] * 7, [2] * 7, [3] * 7, [1, 0, 2, 0, 1, 3, 2]):
            action = held_pulse.encode(states)
            edges, keys, decoded = held_pulse.decode(action, held)
            self.assertEqual(decoded, states)
            self.assertEqual(held_pulse.encode(decoded), action)
            self.assertEqual(keys["up"], states[2] in (1, 2))

    def test_press_when_released_is_hold(self):
        states, final = held_pulse.states_from_edges([{"action": 2, "down": True}],
                                                     {key: False for key in held_pulse.KEYS})
        self.assertEqual(states[2], 1)
        self.assertTrue(final["up"])
        edges, keys, _ = held_pulse.decode(held_pulse.encode(states), {key: False for key in held_pulse.KEYS})
        self.assertEqual(edges, [(2, True)])
        self.assertTrue(keys["up"])

    def test_repress_inside_one_tick(self):
        held = {key: False for key in held_pulse.KEYS}
        held["boost"] = True
        states, final = held_pulse.states_from_edges([{"action": 5, "down": False}, {"action": 5, "down": True}], held)
        self.assertEqual(states[5], 2)
        self.assertTrue(final["boost"])
        edges, keys, _ = held_pulse.decode(held_pulse.encode(states), held)
        self.assertEqual(edges, [(5, False), (5, True)])
        self.assertTrue(keys["boost"])

    def test_tap_when_released(self):
        held = {key: False for key in held_pulse.KEYS}
        states, final = held_pulse.states_from_edges([{"action": 8, "down": True}, {"action": 8, "down": False}], held)
        self.assertEqual(states[6], 3)
        self.assertFalse(final["exceed"])
        edges, keys, _ = held_pulse.decode(held_pulse.encode(states), held)
        self.assertEqual(edges, [(8, True), (8, False)])
        self.assertFalse(keys["exceed"])

    def test_release(self):
        held = {key: False for key in held_pulse.KEYS}
        held["left"] = True
        states, final = held_pulse.states_from_edges([{"action": 0, "down": False}], held)
        self.assertEqual(states[0], 0)
        self.assertFalse(final["left"])
        edges, keys, _ = held_pulse.decode(held_pulse.encode(states), held)
        self.assertEqual(edges, [(0, False)])
        self.assertFalse(keys["left"])

    def test_more_than_two_edges_is_rejected(self):
        with self.assertRaises(ValueError):
            held_pulse.states_from_edges([{"action": 8, "down": True}, {"action": 8, "down": False},
                                          {"action": 8, "down": True}],
                                         {key: False for key in held_pulse.KEYS})


if __name__ == "__main__":
    unittest.main()
