from copy import deepcopy
import math

import pytest

from ccspeech.training.learning_diagnostic import learning_gate, select_panel, validate_output


def records():
    return [{'example_id': f'{label}-{person}-{window}', 'participant_id': f'{label}-{person}',
             'split': 'train', 'domain': 'en', 'label': label}
            for label in (0, 1) for person in range(10) for window in range(3)]


def test_panel_is_order_independent_balanced_and_participant_distinct():
    rows = records()
    chosen = select_panel(rows)
    assert chosen == select_panel(list(reversed(rows)))
    assert len(chosen) == len({row['participant_id'] for row in chosen}) == 16
    assert [row['label'] for row in chosen].count(0) == 8
    assert [row['label'] for row in chosen].count(1) == 8
    assert chosen != select_panel(rows, seed=42)


@pytest.mark.parametrize('field,value', [('split', 'test'), ('split', 'validation'), ('domain', 'zh'), ('label', True)])
def test_rejects_non_train_or_wrong_domain_and_label(field, value):
    rows = records()
    rows[0][field] = value
    with pytest.raises(ValueError): select_panel(rows)


def test_rejects_duplicates_conflicts_and_insufficient_people():
    rows = records()
    with pytest.raises(ValueError): select_panel(rows + [rows[0]])
    bad = deepcopy(rows)
    bad[1]['label'] = 1
    with pytest.raises(ValueError): select_panel(bad)
    with pytest.raises(ValueError): select_panel(rows, per_class=11)


def test_gate_needs_both_classes_and_fixed_panel_not_accuracy_alone():
    item = {'n': 16, 'label_counts': {'0': 8, '1': 8}, 'accuracy': 1., 'f1_hc': 1., 'f1_mci': 1.}
    assert learning_gate(item)
    for change in ({'f1_hc': .89}, {'accuracy': .94}, {'f1_mci': math.nan}, {'n': 17}, {'label_counts': {'0': 1, '1': 15}}):
        assert not learning_gate(dict(item, **change))


def test_output_requires_new_ignored_directory(tmp_path):
    root = tmp_path / 'runs'
    root.mkdir()
    assert validate_output(root / 'new', root) == root / 'new'
    with pytest.raises(ValueError): validate_output(tmp_path / 'outside', root)
    with pytest.raises(ValueError): validate_output(root, root)
    (root / 'existing').mkdir()
    with pytest.raises(FileExistsError): validate_output(root / 'existing', root)
