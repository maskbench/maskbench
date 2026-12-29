"""Case settings for the leak + identity protocol.

The names follow the masking templates in the MaskingOPS interface, plus an emergency case.
A case sets which scores lead the report and whether people are meant to stay visible.
Settings given in the config (leak / identity sections, or per video) override these defaults.
"""

CASES = {
    "clinical": {
        "description": "Clinical movement studies (for example gait or infant seizures). Everyone masked; "
                       "body shape and motion must survive the mask.",
        "lead_scores": ["leak_frames", "face_leak_frames"],
        "keep_visible": False,
    },
    "emergency": {
        "description": "Emergency and hospital footage: several staff, a patient or manikin, fast movement and "
                       "frequent occlusion. Everyone masked.",
        "lead_scores": ["leak_frames", "face_leak_frames"],
        "keep_visible": False,
    },
    "interview": {
        "description": "Interviews and archives: one or two seated people, mostly faces.",
        "lead_scores": ["face_leak_frames"],
        "keep_visible": False,
    },
    "focus_group": {
        "description": "Focus groups and team meetings: several seated people who talk in turn; "
                       "IDs must stay with the same person for turn-taking analysis.",
        "lead_scores": ["face_leak_frames", "id_switches", "id_transfers"],
        "keep_visible": False,
    },
    "gesture": {
        "description": "Gesture research: face and body masked, hands visible.",
        "lead_scores": ["face_leak_frames"],
        "keep_visible": False,
    },
    "classroom": {
        "description": "Classrooms with children and teachers: teacher stays visible, children are masked. "
                       "A child shown is the worst error; needs ground truth naming the teacher.",
        "lead_scores": ["protected_leak_frames", "protected_face_leak_frames", "id_transfers", "kept_hidden_frames"],
        "keep_visible": True,
    },
    "crowd": {
        "description": "Public spaces: many small people; light masking for crowd behaviour.",
        "lead_scores": ["leaked_people", "face_leaked_people"],
        "keep_visible": False,
    },
}


def get_case(name):
    if name is None:
        return None
    if name not in CASES:
        raise ValueError(f"unknown case '{name}'; choose one of {sorted(CASES)}")
    return CASES[name]
