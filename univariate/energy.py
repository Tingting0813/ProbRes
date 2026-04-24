import numpy as np
# import tqdm


def energy_score(samples: np.ndarray, y: np.ndarray, beta: float,
                 rand_set_splits: bool = False, verbose: bool = False):
    """Energy score.

    Args:
        samples: samples from predictive distribution,
          shape (num_pts, num_samples, dim_y)
        y: data from gt distribution
          shape (num_pts, dim_y)
        beta: float in (0, 2)
        verbose: True to print for debugging purposes

    Returns:
        single scalar for energy score

    """
    num_pts, num_samples, dim_y = samples.shape
    assert y.shape == (num_pts, dim_y)

    # check that beta in (0, 2)
    assert (0 < beta) and (beta < 2)

    if verbose:
        for i in range(num_pts):
            print(f'samples at pt_{i}: {samples[i]}')
    # first, split samples into 2 groups
    set_1_size = set_2_size = num_samples // 2
    if rand_set_splits:
        idx_order = np.random.permutation(num_samples)
    else:
        idx_order = np.arange(num_samples)
    set_1_idxs = idx_order[: set_1_size]
    set_2_idxs = idx_order[set_1_size: set_1_size + set_2_size]
    set_1_samples = samples[:, set_1_idxs, :]
    set_2_samples = samples[:, set_2_idxs, :]
    assert set_1_samples.shape == (num_pts, set_1_size, dim_y)
    assert set_2_samples.shape == (num_pts, set_2_size, dim_y)

    if verbose:
        print(f'set_1_samples: {set_1_samples}')
        print(f'set_2_samples: {set_2_samples}')

    score_per_pt = []
    for pt_idx in range(num_pts):
        curr_set_1 = set_1_samples[pt_idx]
        curr_set_2 = set_2_samples[pt_idx]
        curr_y = y[pt_idx]
        if verbose:
            print(f'curr_set_1: {curr_set_1}')
            print(f'curr_set_2: {curr_set_2}')
            print(f'curr_y: {curr_y}')

        assert curr_y.shape == (dim_y,)
        term_1_list = []
        term_2_list = []
        for s_1_sample_idx in range(set_1_size):
            curr_set_1_sample = curr_set_1[s_1_sample_idx]
            assert curr_set_1_sample.shape == (dim_y,)
            if verbose:
                print(f'curr_set_1_sample: {curr_set_1_sample}')
            for s_2_sample_idx in range(set_2_size):
                curr_set_2_sample = curr_set_2[s_2_sample_idx]
                assert curr_set_2_sample.shape == (dim_y,)
                if verbose:
                    print(f'  curr_set_2_sample: {curr_set_2_sample}')

                # term_1
                term_1 = np.linalg.norm(curr_set_1_sample - curr_set_2_sample,
                                        ord=2) ** (beta)
                diff = curr_set_1_sample - curr_set_2_sample
                np.testing.assert_almost_equal(term_1,
                                               np.sqrt(np.sum(diff ** 2)) ** beta, decimal=1)
                term_1_list.append(term_1)
                if verbose:
                    print(f'  term_1: {term_1}')
            # using set 1 to calculate the second term
            term_2 = np.linalg.norm(curr_set_1_sample - curr_y, ord=2) ** (
                beta)
            term_2_list.append(term_2)
            if verbose:
                print(f'term_2: {term_2}')

        assert len(term_1_list) == set_1_size * set_2_size
        assert len(term_2_list) == set_1_size
        # energy score at curent pt_idx
        curr_pt_score = (-1 / 2) * np.mean(term_1_list) + np.mean(term_2_list)
        score_per_pt.append(curr_pt_score)

    assert len(score_per_pt) == num_pts

    score = np.mean(score_per_pt)

    return score
