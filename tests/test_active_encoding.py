"""Check compact graph queries against scoring with the full batch of graphs."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from rdkit import Chem

from molgen.generation.state import ReactionStates, Stage
from molgen.models.policy import HierarchicalPolicyModule


class ActiveEncodingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        data = SimpleNamespace(
            n_bi_reactions=1, n_uni_templates=1, n_clusters=2, max_cluster_size=2,
            fp_dim=8, template_fp_dim=8, cluster_feat_dim=8, bi_reaction_feat_dim=16,
            bi_reaction_feats=torch.randn(1, 16), uni_template_r1_feats=torch.randn(1, 8),
            uni_template_prod_feats=torch.randn(1, 8), cluster_feats=torch.randn(2, 8),
        )
        self.policy = HierarchicalPolicyModule(data, hidden_dim=16, output_dim=8,
                                              num_layers=1, num_heads=2, dropout=0., cond_dim=2)

    def test_mixed_batch_logits_and_gradients_match_full_graph_encoding(self):
        p = self.policy
        stages = [Stage.TERMINAL, Stage.INITIAL_CLUSTER, Stage.TERMINAL, Stage.MOLECULE, Stage.REACTION]
        mols = [Chem.MolFromSmiles(s) if s else None for s in ("CCCCC", None, "CO", "CCN", "CC")]
        ids = (p.cluster_start, p.cluster_start+1)
        leaf_ids = (p.uni_start, p.exit_idx)
        state = ReactionStates(torch.tensor([[s, -1, -1, -1, -1, 0] for s in stages]),
                               legal_actions=[(), ids, (), leaf_ids, (p.exit_idx,)], mols=mols)
        cond = torch.randn(len(mols), 2, requires_grad=True)
        ref_cond = cond.detach().clone().requires_grad_()
        ref = copy.deepcopy(p)
        # Before compaction, forward encoded every graph before inspecting its stage.
        all_queries = ref.query_tower(mols, state.device, cond=ref_cond)
        keys = ref.get_cluster_keys(state.device)
        expected = (all_queries[1] @ keys.T) / (p.output_dim ** .5)
        uni_key = ref.uni_key_encoder(torch.cat([ref.uni_r1_feats, ref.uni_prod_feats], dim=-1))
        uni_score = (all_queries[3] @ uni_key[0]) / (p.output_dim ** .5) + ref.uni_bias[0]
        expected_leaf = torch.stack([uni_score, ref.exit_evaluator(all_queries[3]).squeeze()])
        ref_loss = expected.log_softmax(0)[0] + expected_leaf.log_softmax(0)[1] + all_queries[4].sum() * 0.
        ref_loss.backward()

        with patch.object(p.query_tower, "forward", wraps=p.query_tower.forward) as encoder:
            result = p(state, cond)
        encoder.assert_called_once()
        self.assertEqual(encoder.call_args.args[0], [mols[1], mols[3], mols[4]])
        torch.testing.assert_close(encoder.call_args.kwargs["cond"], cond[[1, 3, 4]])
        self.assertEqual(result.action_ids, [(p.exit_idx,), ids, (p.exit_idx,), leaf_ids, (p.exit_idx,)])
        torch.testing.assert_close(result.rows[1], expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result.rows[3], expected_leaf, rtol=1e-5, atol=1e-5)
        for i in (0, 2, 4):
            torch.testing.assert_close(result.rows[i], torch.zeros(1))
        loss = result.rows[1].log_softmax(0)[0] + result.rows[3].log_softmax(0)[1] + result.rows[4][0]
        loss.backward()
        torch.testing.assert_close(cond.grad, ref_cond.grad, rtol=2e-4, atol=2e-5)
        for name, param in p.named_parameters():
            ref_grad = ref.get_parameter(name).grad
            if ref_grad is None:
                self.assertIsNone(param.grad, name)
            else:
                torch.testing.assert_close(param.grad, ref_grad, rtol=2e-4, atol=2e-5, msg=name)

    def test_all_terminal_returns_each_exit_without_encoding(self):
        mols = [Chem.MolFromSmiles("CCCCCC"), None]
        state = ReactionStates(torch.tensor([[Stage.TERMINAL, -1, -1, -1, -1, 0]] * 2), mols=mols)
        with patch.object(self.policy.query_tower, "forward") as encoder:
            result = self.policy(state, torch.zeros(2, 2))
        encoder.assert_not_called()
        self.assertEqual(result.action_ids, [(self.policy.exit_idx,)] * 2)
        for row in result.rows:
            torch.testing.assert_close(row, torch.zeros(1))
            self.assertFalse(row.requires_grad)


if __name__ == "__main__":
    unittest.main()
