#!/usr/bin/env python3
"""PR の CI で動かす軽量ユニットテストの一覧と実行役。

  python3 scripts/run_ci_tests.py [--fail-on-skip] [--list] [test_mem_trace ...]

対象は、GPU・JAX・numpy・デュエルエンジン・Docker デーモン・systemd・未追跡の experiments/ がない通常の clone で通るものだけ。
Node.js は要る（test_board_sim_search・test_board_sim_interrupt_eval が探索スクリプトを偽エンジンで動かす。GitHub の ubuntu-latest には入っている）。
tests/test_*.py を増やしたら、SUITE か NOT_IN_CI に登録する（tests/test_run_ci_tests.py が登録漏れを見つける）。
--fail-on-skip は、環境の不足でテストが黙って飛ばされて CI が空洞化するのを防ぐ。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]

DEMOS = '未追跡の手本・cards.cdb・語彙が必要'
ASSETS = '共通入口が、未追跡の共有資産（cards.cdb・ネイティブ）の実物を必要とする'
LAUNCHERS = '未追跡の experiments/ の独自ランチャーが必要'
HOST = '共通入口が載せる /home/ubuntu/.local/opt がこのホストにしかない'
JAX = 'JAX が必要（学習用コンテナで動かす）'
NUMPY_ONLY = 'numpy が必要（学習用コンテナで動かす）'
MAIN_TREE = 'メイン作業ツリーの絶対パスか未追跡の experiments/ が必要'

# モジュール -> {CI で動かさない「クラス」または「クラス.テスト」: 理由}
SUITE: dict[str, dict[str, str]] = {
    'test_arena_self_negate_guard': {'EngineTest': 'numpy・JAX とアリーナの未追跡資産が必要（probe_container.sh で動かす）'},
    'test_board_sim_collect_failures': {},
    'test_board_sim_compare_decks': {},
    'test_board_sim_compare_routes': {},
    'test_board_sim_decode': {},
    'test_board_sim_interrupt_eval': {},
    'test_board_sim_reproduce': {},
    'test_board_sim_search': {},
    'test_board_sim_to_demo': {},
    'test_ckpt_verify_pack': {'Verify': JAX},
    'test_disruption_audit': {'RealDataTest': '未追跡のカード DB と対局記録が必要'},
    'test_git_pre_commit_check': {},
    'test_launcher_guard': {
        'TestCommonLaunchers': ASSETS,
        'TestLaunchers': LAUNCHERS,
        'TestDrivers': LAUNCHERS,
        'TestSettings.test_a_launcher_cannot_loosen_it': ASSETS,
    },
    'test_lint_changed_python': {},
    'test_lint_changed_shell': {},
    'test_mem_trace': {'MemTrace.test_stop_and_duration': '0.35 秒間の測定回数がちょうど 4 回であることを見るので、混んだ CI では揺れる'},
    'test_resource_guard': {
        'Scripts.test_containers': ASSETS,
        'Scripts.test_detach_releases_after_result': ASSETS,
        'Scripts.test_sequential_foreground_runs': ASSETS,
        'Worktree.test_containers': HOST,
        'Worktree.test_own_assets_come_first': HOST,
    },
    'test_rl_anchor_t2': {
        'Files.test_elf_train_unchanged': '未追跡の elf_train.py が必要',
        'RealData': DEMOS,
        'Loss': JAX,
        'Skip': JAX,
    },
    'test_rl_compact': {
        'Compact': NUMPY_ONLY,
        'Same': JAX,
        'Exact': JAX,
        'Connect': NUMPY_ONLY,
        'WrongModel': JAX,
    },
    'test_rl_eval_compare': {},
    'test_rl_focus': {'NumpyTest': 'numpy と未追跡の elf_train.py が必要'},
    'test_rl_run_report': {},
    'test_run_ci_tests': {},
    'test_self_negate_guard': {
        'ConnectionTest': JAX,
        'RealDataTest': '未追跡のカード DB と対局記録が必要',
        'RetrogradeAndLangTest.test_retrograde_real_db_allowed': '未追跡のカード DB が必要',
    },
    'test_verify': {
        **{name: DEMOS for name in ('TestBaseline', 'TestItem1', 'TestColumns', 'TestItem2', 'TestItem3', 'TestItem4',
                                    'TestPolicy')},
        'TestRealEngine': '本物のデュエルエンジンが必要（学習用コンテナで動かす）',
    },
    'test_verify_gate': {
        'TestLauncher': DEMOS,
        'TestRequire': DEMOS,
        'TestCompatibility.test_dryrun_is_byte_identical': MAIN_TREE,
        'TestCompatibility.test_replay_env_digests': MAIN_TREE,
        'TestCompatibility.test_map40b_entry_is_doubled': MAIN_TREE,
    },
}

NUMPY = 'numpy が必要（未追跡の実験コードや旧環境のパスにも依存する）'
UNTRACKED = '未追跡の実験コードを import する'
OLD_HOST = '旧環境の絶対パス /home/hatk8/projects/yugioh-ai を読む'
# ファイルごと CI で動かさないもの -> 理由
NOT_IN_CI: dict[str, str] = {
    **dict.fromkeys(('test_artmage_batch', 'test_artmage_continuous', 'test_artmage_continuous_v2', 'test_artmage_hand_branch',
                     'test_artmage_pilot', 'test_artmage_rl_training', 'test_b2b_rehearsal', 'test_center_placement_remix',
                     'test_continuous_learning', 'test_continuous_opening_backend', 'test_evaluation_regressions',
                     'test_opening_rehearsal'), NUMPY),
    **dict.fromkeys(('test_artmage_functional_compare', 'test_artmage_imperm_tradeoff', 'test_artmage_opponent_turn_probe',
                     'test_artmage_parallel', 'test_artmage_relative_score_retention', 'test_artmage_response_context_retention',
                     'test_artmage_response_coverage', 'test_artmage_response_learning', 'test_artmage_scoped_response_adapter',
                     'test_artmage_unseen_response_probe', 'test_opening_rehearsal_runner'), UNTRACKED),
    **dict.fromkeys(('test_b2b_demo_policy', 'test_b2b_policy', 'test_capability_probe_analysis', 'test_handtrap_analysis',
                     'test_landing_compare_policy', 'test_policy_entries', 'test_zaren_analysis'), OLD_HOST),
    'test_evaluate_candidate_reference': JAX,
}


def cases(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def load(module: str) -> unittest.TestSuite:
    """SUITE の除外を引いたテスト。もう存在しない除外が残っていれば止める。"""
    unused = set(SUITE[module])
    chosen = unittest.TestSuite()
    prefix = f'tests.{module}.'
    for case in cases(unittest.defaultTestLoader.loadTestsFromName(f'tests.{module}')):
        name = case.id().removeprefix(prefix)
        hit = {name, name.split('.')[0]} & set(SUITE[module])
        unused -= hit
        if not hit:
            chosen.addTest(case)
    # 読み込みに失敗したモジュールは _FailedTest として残り、実行時に原因付きで失敗する。
    if unused and not any(type(c).__name__ == '_FailedTest' for c in chosen):
        raise SystemExit(f'[run-ci-tests] {module}: 存在しないテストが除外されています: {", ".join(sorted(unused))}')
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('modules', nargs='*', metavar='module', help='動かすモジュール（既定: SUITE の全部）')
    parser.add_argument('--fail-on-skip', action='store_true', help='スキップされたテストがあれば失敗にする')
    parser.add_argument('--list', action='store_true', help='動かすテストの名前を表示して終了する')
    args = parser.parse_args(argv)
    unknown = sorted(set(args.modules) - set(SUITE))
    if unknown:
        parser.error(f'SUITE にありません: {", ".join(unknown)}')

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    suite = unittest.TestSuite(load(m) for m in args.modules or SUITE)
    loaded = list(cases(suite))
    failed_loads = [c for c in loaded if type(c).__name__ == '_FailedTest']
    if args.list:
        if failed_loads:
            print('[run-ci-tests] テストの読み込みに失敗しました:',
                  *(f'  {c.id()}: {getattr(c, "_exception", "")}' for c in failed_loads),
                  sep='\n', file=sys.stderr)
            return 1
        for case in loaded:
            print(case.id())
        return 0
    if not loaded:
        print('[run-ci-tests] 実行対象のテストが 0 件でした。SUITE と除外設定を確認してください。', file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print('[run-ci-tests] 実行対象のテストが 0 件でした。SUITE と除外設定を確認してください。', file=sys.stderr)
        return 1
    if args.fail_on_skip and result.skipped:
        print(f'[run-ci-tests] {len(result.skipped)} 件がスキップされました。環境を直すか、理由を付けて SUITE の除外に登録してください:',
              *(f'  {case.id()}: {why}' for case, why in result.skipped), sep='\n', file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
