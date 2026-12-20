"""bullet_cluster_full_assessment.py - the full assessment (cluster_full_assessment.py) for the Bullet Cluster.
    python3 -m Phase3_testing.bullet_cluster_full_assessment all      the same as  python3 -m Phase3_testing.cluster_full_assessment Bullet all
Every command of cluster_full_assessment.py works here; the cluster is always the Bullet. Results: outputs/bullet_cluster_full_assessment/."""
import sys
from Phase3_testing.cluster_full_assessment import cli

if __name__ == "__main__":
    cli(["Bullet"] + [a for a in sys.argv[1:] if a != "Bullet"])
