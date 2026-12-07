"""First-reaction role constraints with a real, overlapping-role data bundle."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from rdkit import Chem

from molgen.data.manager import ChemicalDataManager
from molgen.data.preparation.config import PreparationConfig
from molgen.data.preparation.pipeline import run
from molgen.generation.environment import HierarchicalChemicalEnv, ACTION_SCHEMA_VERSION
from molgen.generation.state import Stage
from molgen.generation.reactions import ReactionResult
from molgen.generation.trajectory import record_step
from molgen.generation.distributions import sample_compact
from molgen.training.assembly import ModelConfig, create_model


class InitialRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        source, templates = root/'blocks.csv', root/'templates.txt'
        source.write_text('mol_id,SMILES\nx,CO\ny,NS\nc,C\no,O\nn,N\ns,S\n', encoding='utf-8')
        # x matches A=[C:1] and B=[O:1]; y matches C=[N:2] and D=[S:2].
        templates.write_text('[C:1].[N:2]>>[C:1][N:2]\n'
                             '[O:1].[S:2]>>[O:1][S:2]\n'
                             '[C:1]>>[C:1]\n[O:1]>>[O:1]\n', encoding='utf-8')
        cls.bundle = root/'bundle'
        run(PreparationConfig(source, templates, cls.bundle, workers=1, max_cluster_size=10))
        cls.dm = ChemicalDataManager(cls.bundle)
        cls.addClassCleanup(cls.dm.close)
        cls.roles = {smarts: rid for rid, smarts in cls.dm.roles.items()}
        cls.a, cls.b = cls.roles['[C:1]'], cls.roles['[O:1]']
        cls.c, cls.d = cls.roles['[N:2]'], cls.roles['[S:2]']

    def setUp(self):
        self.env = HierarchicalChemicalEnv(self.dm, max_steps=3)

    def advance(self, state, action, env=None):
        env = env or self.env
        return env.step(state, env.actions_from_tensor(torch.tensor([[action]])))

    def member(self, role, smiles):
        for cid in self.dm.role_to_clusters[role]:
            for pos in range(self.dm.get_cluster_size(cid)):
                if self.dm.get_cluster_member(cid, pos)['smiles'] == smiles:
                    return cid, pos
        self.fail(f'Missing fixture member {role}: {smiles}')

    def initial(self, role, env=None, minimum=1):
        env = env or self.env
        state = env.reset((1,), min_reaction_steps=minimum)
        cid, pos = self.member(role, 'CO')
        state = self.advance(state, env.cluster_start+cid, env)
        return self.advance(state, env.mol_start+pos, env)

    def binary(self, template, order=1, env=None):
        env = env or self.env
        return env.bi_start+self.dm.bi_reaction_to_idx[template, order]

    def unary(self, template, env=None):
        return (env or self.env).uni_start+self.dm.uni_template_indices.index(template)

    def partner(self, state, role, smiles='NS', env=None):
        env = env or self.env
        cid, pos = self.member(role, smiles)
        state = self.advance(state, env.cluster_start+cid, env)
        return state, env.mol_start+pos

    def test_initial_binary_roles_and_cache_are_separate(self):
        for role, tid, forbidden in ((self.a, 0, 1), (self.b, 1, 0), (self.a, 0, 1)):
            state = self.initial(role)
            self.assertEqual(state.initial_role_ids, [role])
            self.assertEqual(tuple(state.legal_actions[0]), (self.binary(tid),))
            with self.assertRaisesRegex(ValueError, '非法动作'):
                self.advance(state, self.binary(forbidden))
        self.assertIn((self.a,), self.env._candidate_cache.cache)
        self.assertIn((self.b,), self.env._candidate_cache.cache)

    def test_first_unary_is_restricted_then_product_regains_all_roles(self):
        for role, tid, own_unary, other_unary, partner_role in (
                (self.a, 0, 2, 3, self.c), (self.b, 1, 3, 2, self.d)):
            state = self.advance(self.initial(role), self.binary(tid))
            state, _ = self.partner(state, partner_role)
            self.assertEqual(state.initial_role_ids, [role])
            self.assertIn(self.unary(own_unary), state.legal_actions[0])
            self.assertNotIn(self.unary(other_unary), state.legal_actions[0])
            after = self.advance(state, self.unary(own_unary))
            self.assertEqual(Chem.MolToSmiles(after.mols[0]), 'CO')
            self.assertEqual(after.reaction_steps.tolist(), [1])
            self.assertEqual(after.initial_role_ids, [-1])
            self.assertEqual(set(after.legal_actions[0]), {self.binary(0), self.binary(1)})
            row = record_step(self.env, state, after, 0, self.unary(own_unary), 0., 0.)
            self.assertEqual((row['initial_role_before'], row['initial_role_after']), (role, -1))

    def test_binary_success_releases_constraint(self):
        state = self.advance(self.initial(self.a), self.binary(0))
        state, action = self.partner(state, self.c)
        after = self.advance(state, action)
        self.assertEqual(after.reaction_steps.tolist(), [1])
        self.assertEqual(after.initial_role_ids, [-1])
        expected, _ = self.dm.get_candidate_reactions(self.dm.get_matching_roles(after.mols[0]))
        self.assertEqual(set(after.legal_actions[0]), {self.env.bi_start+i for i in expected})

    def test_same_partner_after_product_executes_selected_template(self):
        # Make a genuine first product (identity unary), then use each route to y.
        first = self.advance(self.initial(self.a), self.binary(0))
        first, _ = self.partner(first, self.c)
        product = self.advance(first, self.unary(2))
        for tid, role in ((0, self.c), (1, self.d)):
            state = self.advance(product, self.binary(tid))
            legal_cids = [a-self.env.cluster_start for a in state.legal_actions[0]]
            self.assertTrue(all(self.dm.cluster_to_role[cid] == role for cid in legal_cids))
            state, action = self.partner(state, role)
            with patch.object(self.dm, 'execute_reaction', wraps=self.dm.execute_reaction) as execute:
                after = self.advance(state, action)
            args = execute.call_args.args
            self.assertEqual((Chem.MolToSmiles(args[0]), Chem.MolToSmiles(args[1]), args[2]), ('CO', 'NS', tid))
            self.assertEqual(after.reaction_steps.tolist(), [2])

    def test_internal_jump_preserves_role_for_unary_only(self):
        unary_local = self.dm.uni_template_indices.index(2)
        with patch.object(self.dm, 'get_candidate_reactions', return_value=(set(), [unary_local])):
            state = self.initial(self.a)
            self.assertEqual(tuple(state.legal_actions[0]), (self.env.exit_idx,))
            state = self.advance(state, self.env.exit_idx)
            self.assertEqual(state.initial_role_ids, [self.a])
            self.assertEqual(tuple(state.legal_actions[0]), (self.unary(2),))
            after = self.advance(state, self.unary(2))
            self.assertEqual(after.initial_role_ids, [-1])

    def test_dead_end_uses_existing_minimum_policy_without_role_fallback(self):
        for policy in ('soft', 'strict'):
            env = HierarchicalChemicalEnv(self.dm, max_steps=3, minimum_policy=policy)
            original = self.dm.get_candidate_reactions
            def candidates(roles):
                return (set(), []) if tuple(roles) == (self.a,) else original(roles)
            with patch.object(self.dm, 'get_candidate_reactions', side_effect=candidates):
                state = self.initial(self.a, env)
                state = self.advance(state, env.exit_idx, env)
                self.assertEqual(tuple(state.legal_actions[0]), (env.exit_idx,))
                state = self.advance(state, env.exit_idx, env)
            self.assertEqual(state.terminal_reasons, ['below_minimum'])
            self.assertEqual(state.initial_role_ids, [-1])
            self.assertEqual(state.mols[0] is not None, policy == 'soft')

    def test_failure_and_zero_reaction_limit_clear_role(self):
        state = self.advance(self.initial(self.a), self.binary(0))
        state, _ = self.partner(state, self.c)
        with patch.object(self.dm, 'execute_reaction', return_value=ReactionResult(None, 'no_product')):
            state = self.advance(state, self.unary(2))
        self.assertEqual(state.terminal_reasons, ['reaction_failed'])
        self.assertEqual(state.initial_role_ids, [-1])
        self.assertIsNotNone(state.mols[0])
        env = HierarchicalChemicalEnv(self.dm, max_steps=0)
        state = self.initial(self.a, env, minimum=0)
        state = self.advance(state, env.exit_idx, env)
        state = self.advance(state, env.exit_idx, env)
        self.assertEqual(state.terminal_reasons, ['max_steps'])
        self.assertEqual(state.initial_role_ids, [-1])

    def test_state_batch_lifecycle_and_missing_role_rejection(self):
        states = self.initial(self.a)
        states.extend(self.initial(self.b))
        clone = states.clone()
        clone.initial_role_ids[0] = self.b
        self.assertEqual(states.initial_role_ids, [self.a, self.b])
        self.assertEqual(states[torch.tensor([False, True])].initial_role_ids, [self.b])
        states[[0, 1]] = states[[1, 0]]
        self.assertEqual(states.initial_role_ids, [self.b, self.a])
        self.env.update_masks(states)
        self.assertEqual([tuple(v) for v in states.legal_actions], [(self.binary(1),), (self.binary(0),)])
        missing = states[0]
        missing.initial_role_ids[0] = -1
        with self.assertRaisesRegex(ValueError, '缺少初始角色'):
            self.env.update_masks(missing)
        for roles in ([], [True], [-2], [1.5]):
            with self.assertRaises(ValueError):
                self.env.States(states[0].tensor, initial_role_ids=roles)

    def test_policy_exploration_gradient_and_checkpoint_semantics(self):
        model = create_model(self.bundle, ModelConfig(max_reaction_steps=3, min_reaction_steps=1,
            hidden_dim=16, output_dim=8, num_layers=1, num_heads=2, dropout=0., sampling_tau=.9))
        self.addCleanup(model.close)
        env = model.env
        states = []
        for role, tid, partner_role in ((self.a, 0, self.c), (self.b, 1, self.d)):
            state = self.advance(self.initial(role, env), self.binary(tid, env=env), env)
            state, _ = self.partner(state, partner_role, env=env)
            states.append(state)
        batch = states[0]
        batch.extend(states[1])
        cond = torch.ones(2, model.policy.cond_dim)
        target = model.policy(batch, cond=cond)
        with torch.no_grad():
            behavior = model.sampling_policy(batch, cond=cond)
        for _ in range(12):
            actions, log_pf, _ = sample_compact(behavior, target, torch.ones(2), torch.ones(2), batch.is_sink)
            for i, action in enumerate(actions.tolist()):
                self.assertIn(action, batch.legal_actions[i])
        (-log_pf.sum()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.policy.parameters() if p.grad is not None))
        self.assertTrue(any(p.grad is not None for p in model.policy.parameters()))
        current = model.state_dict()
        model.load_state_dict(current)
        old = copy.deepcopy(current)
        old['semantic_config']['action_schema'] = 3
        self.assertEqual(ACTION_SCHEMA_VERSION, 4)
        with self.assertRaisesRegex(ValueError, '不兼容'):
            model.load_state_dict(old)


if __name__ == '__main__':
    unittest.main()
