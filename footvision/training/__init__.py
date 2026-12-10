"""Phase 1 tooling: pre-annotation export, hard examples, dataset builder, fine-tune launcher.

Every video that enters a training set passes `guard.check_training_video`, which refuses
test-set videos by path AND content fingerprint, including clips cut from them.
"""
