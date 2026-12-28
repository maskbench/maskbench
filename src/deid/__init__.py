"""Leak + identity protocol: scores the output of a masking pipeline rather than a pose estimator.

- leak.py: does a person or a face show through the mask?
- identity.py: are the IDs that come with the masks stable, and do they ever move to another person?
- protocol.py: runs both for every video and method listed in the config and writes a report.
"""
