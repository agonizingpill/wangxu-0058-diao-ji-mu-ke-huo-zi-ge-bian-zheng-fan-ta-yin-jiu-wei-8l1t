-- Three-seat verification shifts: paper issuance one sheet per call, shared
-- seats across concurrent submitters, and teaching-sample-driven re-picks.
CREATE TABLE verification_shifts (
    code text PRIMARY KEY,
    seat_capacity integer NOT NULL DEFAULT 3 CHECK (seat_capacity = 3),
    status text NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed')),
    created_by text NOT NULL REFERENCES users(username),
    created_at timestamptz NOT NULL DEFAULT now(),
    closed_at timestamptz
);

-- One row per 领纸 call: exactly one sheet occupies one of the three seats.
-- The unique constraints are the database backstop for "shared three seats"
-- and "at most one sheet per plate" under concurrent submissions.
CREATE TABLE paper_issues (
    issue_ref text PRIMARY KEY,
    shift_code text NOT NULL REFERENCES verification_shifts(code),
    seat_no integer NOT NULL CHECK (seat_no BETWEEN 1 AND 3),
    rubbing_code text NOT NULL REFERENCES edge_rubbings(code),
    frame_code text NOT NULL REFERENCES wood_type_frames(code),
    plate_marker text NOT NULL,
    issued_by text NOT NULL REFERENCES users(username),
    issued_at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL DEFAULT 'issued' CHECK (status IN ('issued','verified')),
    UNIQUE (shift_code, seat_no),
    UNIQUE (shift_code, rubbing_code),
    UNIQUE (shift_code, plate_marker)
);
CREATE INDEX paper_issues_rubbing_idx ON paper_issues(rubbing_code);

-- Late-arriving physical verification records. Each one is appended to the
-- teaching samples under its real physical orientation (example_code), and
-- the occupied seat stays verified while empty seats are re-selected.
CREATE TABLE shift_verifications (
    verification_ref text PRIMARY KEY,
    issue_ref text NOT NULL UNIQUE REFERENCES paper_issues(issue_ref),
    shift_code text NOT NULL REFERENCES verification_shifts(code),
    rubbing_code text NOT NULL REFERENCES edge_rubbings(code),
    orientation text NOT NULL CHECK (orientation IN ('forward','mirrored')),
    example_code text NOT NULL UNIQUE REFERENCES reading_exemplars(code),
    recorded_by text NOT NULL REFERENCES users(username),
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX shift_verifications_shift_idx ON shift_verifications(shift_code);

-- Latest evaluated order set for a shift, keyed by the teaching digest it was
-- computed against so unchanged 教样 keeps executing the chosen 单 while a
-- late record forces a fresh re-pick of the empty seats.
CREATE TABLE shift_plans (
    shift_code text PRIMARY KEY REFERENCES verification_shifts(code),
    training_digest text NOT NULL CHECK (length(training_digest) = 64),
    orders jsonb NOT NULL,
    chosen_order jsonb NOT NULL,
    completion jsonb NOT NULL DEFAULT '[]'::jsonb,
    updated_at timestamptz NOT NULL DEFAULT now()
);
