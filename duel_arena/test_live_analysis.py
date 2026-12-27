"""Validation, privacy, and isolation tests for external-duel snapshot analysis."""
import unittest
import numpy as np
from .card_db import CardDatabase
from .catalog import CARDS_CDB_JA, STRINGS_CONF_JA
from .live_analysis import build_observation, analyze, card_choices


def sample():
    return dict(model_id='artmage-s0021', cards=[dict(owner='self', zone='hand', code=14558127, position=8)], own_lp=8000, opp_lp=8000, turn=1, phase='main1', own_first=True, own_turn=True, own_deck_count=35, opp_deck_count=35, opp_hand_count=5, opp_extra_count=15)


class LiveAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .engine import ModelPool
        cls.db = CardDatabase(CARDS_CDB_JA, STRINGS_CONF_JA)
        cls.pool = ModelPool()

    def test_no_secret_identities_and_counts(self):
        obs, _ = build_observation(sample(), self.db, self.pool.id_codes)
        self.assertEqual(obs['cards_'].shape, (1, 160, 41))
        self.assertEqual(obs['global_'][0, 8:22].tolist(), [35, 1, 0, 0, 0, 0, 0, 35, 5, 0, 0, 0, 0, 15])
        opp = obs['cards_'][0][obs['cards_'][0, :, 4] == 1]
        self.assertTrue((opp[:, :2] == 0).all())
        self.assertTrue((opp[:, 7:] == 0).all())
        for row in [dict(owner='opponent', zone='hand', code=14558127, position=8), dict(owner='opponent', zone='szone', slot=0, code=14558127, position=8)]:
            data = sample(); data['cards'].append(row)
            with self.assertRaises(ValueError):
                build_observation(data, self.db, self.pool.id_codes)

    def test_invalid_inputs(self):
        for key, value in [('own_lp', -1), ('turn', 0), ('opp_hand_count', 5.5), ('phase', 'wrong'), ('own_turn', 'true'), ('opponent_hand', [14558127])]:
            data = sample(); data[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_observation(data, self.db, self.pool.id_codes)
        data = sample()
        data['cards'] = [dict(owner='self', zone='mzone', code=14558127, position=1, slot=0)] * 2
        with self.assertRaises(ValueError):
            build_observation(data, self.db, self.pool.id_codes)

    def test_deck_card_choices(self):
        choices = card_choices(self.db, 'Artmage')
        self.assertTrue(any(c['extra'] for c in choices))
        self.assertTrue(all(c['count'] > 0 for c in choices))
        self.assertTrue(all('desc' in c and 'attribute' in c and 'race' in c for c in choices))
        all_choices = card_choices(self.db, query='青眼')
        self.assertEqual(len({c['name'] for c in all_choices}), len(all_choices))
        exact = card_choices(self.db, query='灰流うらら')
        self.assertTrue(exact and exact[0]['code'] == 14558127)
        by_codes = card_choices(self.db, codes=[14558127])
        self.assertEqual([c['code'] for c in by_codes], [14558127])
        self.assertTrue(any(c['code'] == 14558127 for c in card_choices(self.db, query='14558127')))

    def test_real_inference_is_stateless_and_does_not_create_duel(self):
        from .server import ARENA, ArenaHandler
        from http.server import ThreadingHTTPServer
        import threading, urllib.request, json
        sess = ARENA._ensure_session_unlocked()
        before = sess.get_state_unlocked()
        # Check manually encoded known-hand features against the native encoder,
        # rather than merely reproducing our own formulas in the test.
        viewer = int(sess.info['to_play'][0])
        hand = [c for c in sess.snapshot['cards'] if c['controller'] == viewer and c['location'] == 2]
        observed = sample()
        observed['cards'] = [dict(owner='self', zone='hand', code=c['code'], position=8) for c in hand]
        manual, _ = build_observation(observed, self.db, self.pool.id_codes)
        native_hand = sess.obs['cards_'][0]
        native_hand = native_hand[(native_hand[:, 2] == 2) & (native_hand[:, 4] == 0)]
        manual_hand = manual['cards_'][0]
        manual_hand = manual_hand[(manual_hand[:, 2] == 2) & (manual_hand[:, 4] == 0)]
        np.testing.assert_array_equal(native_hand, manual_hand)
        result = analyze(sample(), self.db, self.pool)
        self.assertTrue(np.isfinite(result['value']))
        self.assertTrue(result['experimental'])
        self.assertNotIn('win_prob', result)
        self.assertGreater(len(result['candidates']), 1)
        self.assertAlmostEqual(sum(c['prob'] for c in result['candidates']), 1.0, places=5)
        self.assertTrue(all(not c['legality_verified'] for c in result['candidates']))
        self.assertTrue(all(c['card_index'] in (None, 0) for c in result['candidates']))
        observed_opp_turn = sample(); observed_opp_turn['own_turn'] = False
        response = analyze(observed_opp_turn, self.db, self.pool)
        self.assertTrue(any('効果発動' in c['label'] for c in response['candidates']))
        self.assertFalse(any('通常召喚' in c['label'] for c in response['candidates']))
        self.assertEqual(result['value'], analyze(sample(), self.db, self.pool)['value'])
        after = sess.get_state_unlocked()
        self.assertEqual(before, after)
        server = ThreadingHTTPServer(('127.0.0.1', 0), ArenaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with urllib.request.urlopen(url + '/live') as r:
                self.assertIn('実戦の手動解析', r.read().decode())
            req = urllib.request.Request(url + '/api/live/analyze', data=json.dumps(sample()).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertTrue(json.load(r)['experimental'])
            eff_req = urllib.request.Request(
                url + '/api/live/effect_suggestions',
                data=json.dumps({'code': 97556336, 'deck_id': 'Artmage', 'cards': [], 'source_zone': 'mzone'}).encode(),
                headers={'Content-Type': 'application/json'},
            )
            with urllib.request.urlopen(eff_req, timeout=30) as r:
                eff_res = json.load(r)
                self.assertEqual(eff_res['card']['code'], 97556336)
                self.assertTrue(any(c['code'] == 23829452 for o in eff_res['options'] for s in o['steps'] for c in s['candidates']))
            self.assertEqual(before, sess.get_state_unlocked())
        finally:
            server.shutdown(); server.server_close()
            sess.close(); ARENA.session = None

    def test_effect_suggestions(self):
        from .live_effects import effect_suggestions
        med = effect_suggestions(self.db, 97556336, 'Artmage', [], 'mzone')
        self.assertFalse(med['auto_grave_after'])
        self.assertEqual(med['options'][0]['steps'][0]['destinations'], ['hand', 'mzone'])
        names = {c['name'] for c in med['options'][0]['steps'][0]['candidates']}
        self.assertIn('アルトメギアの獄神獣', names)

        term = effect_suggestions(self.db, 25661743, 'Artmage', [], 'hand')
        self.assertTrue(term['auto_grave_after'])
        self.assertEqual(len(term['options'][0]['steps']), 2)
        self.assertEqual(term['options'][0]['steps'][0]['destinations'], ['grave'])
        self.assertEqual(term['options'][0]['steps'][1]['destinations'], ['hand'])

        kagari = effect_suggestions(self.db, 63288573, 'SkyStriker', [{'owner': 'self', 'zone': 'grave', 'code': 63166095}], 'mzone')
        self.assertIn('閃刀起動－エンゲージ', [c['name'] for c in kagari['options'][0]['steps'][0]['candidates']])

        ash = effect_suggestions(self.db, 14558127, 'SkyStriker', [], 'hand')
        self.assertEqual(ash['options'], [])


if __name__ == '__main__':
    unittest.main()
