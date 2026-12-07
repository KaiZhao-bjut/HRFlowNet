"""Compose raw measurements and reward transforms for a bound training session."""
from molgen.scoring.raw import MolecularScorer
from molgen.scoring.transforms import RewardTransform


class MolecularReward:
    def __init__(self, config=None, *, docking=None, device="cpu"):
        self.transform = RewardTransform(config, device=device)
        self.config, self.device = self.transform.config, self.transform.device
        self.raw_scorer = MolecularScorer(docking=docking, objectives=self.config.objectives,
                                          monitor_metrics=self.config.monitor_metrics)
        self.docking = docking
        self.objective_names = self.raw_scorer.objective_names

    @property
    def configuration(self):
        return dict(reward=self.config.to_dict(), raw=self.raw_scorer.configuration)

    def __call__(self, mols, reaction_counts, conditions, *, batch_id=None):
        return self.transform(self.raw_scorer(mols, batch_id=batch_id), reaction_counts, conditions)
