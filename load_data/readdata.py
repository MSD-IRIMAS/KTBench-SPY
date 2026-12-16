import numpy as np
import itertools
from tqdm import tqdm

class DataReader():
    def __init__(self, train_path, test_path, maxstep, numofques,
                 q_matrices=None, behavior_train=None, behavior_test=None,
                 embed_dim=16, threshold=1000):
        self.train_path = train_path
        self.test_path = test_path
        self.maxstep = maxstep
        self.numofques = numofques
        self.q_matrices = q_matrices or []
        self.q_feature_dim = sum(mat.shape[1] for mat in self.q_matrices)
        # behavior_train / behavior_test: ndarray (n_students, max_len, n_behav_feats), one vector per interaction
        self.behavior_train = behavior_train  # None if not using behavior
        self.behavior_test  = behavior_test
        self.b_feature_dim  = behavior_train.shape[2] if behavior_train is not None else 0
        self.embed_dim = embed_dim
        self.threshold = threshold

    def _question_features(self, q):
        if self.q_feature_dim == 0:
            return None
        features = []
        for mat in self.q_matrices:
            if q < mat.shape[0]:
                features.append(mat[q])
            else:
                features.append(np.zeros(mat.shape[1], dtype=np.float32))
        return np.concatenate(features, axis=0)

    def getData(self, file_path, return_kqn_format=False, behavior_lookup=None):
        """
        behavior_lookup: ndarray (n_students, max_len, n_behav_feats) or None.
        When provided, the behavior of interaction j is appended at step j.
        """
        data = []
        # Only used if random vector is enabled
        use_random_vectors = self.numofques > self.threshold
        true_labels = [] if use_random_vectors else None

        # KQN-specific
        in_data_list = []
        next_skills_list = []
        correctness_list = []
        seq_len_list = []
        mask_list = []

        if use_random_vectors:
            print(f"Using random vector projection (2M={2 * self.numofques}) -> embed_dim={self.embed_dim}")
            n_vectors = np.random.normal(0, 1, size=(2 * self.numofques, self.embed_dim))
        else:
            print(f"Using standard one-hot encoding (2M={2 * self.numofques})")

        # First, count number of records
        with open(file_path, 'r') as file:
            num_lines = sum(1 for _ in file)
        num_records = num_lines // 3

        # Total extra features beyond KT encoding
        extra_dim = self.q_feature_dim + (behavior_lookup.shape[2] if behavior_lookup is not None else 0)

        student_idx = 0
        with open(file_path, 'r') as file:
            for len_line, ques_line, ans_line in tqdm(itertools.zip_longest(*[file] * 3), total=num_records, desc="Processing records"):
                length = int(len_line.strip().strip(','))
                questions = [int(q) for q in ques_line.strip().strip(',').split(',')]
                answers = [int(a) for a in ans_line.strip().strip(',').split(',')]

                slices = length // self.maxstep + (1 if length % self.maxstep > 0 else 0)

                for i in range(slices):
                    start = i * self.maxstep
                    end = min(start + self.maxstep, length)
                    steps = end - start

                    # Allocate interaction vector
                    if use_random_vectors:
                        interaction = np.zeros((self.maxstep, self.embed_dim + extra_dim))
                    else:
                        interaction = np.zeros((self.maxstep, 2 * self.numofques + extra_dim))

                    if return_kqn_format:
                        next_skills = np.zeros((self.maxstep, self.numofques))
                        correctness = np.zeros((self.maxstep,))
                        mask = np.zeros((self.maxstep,), dtype=bool)

                    for j in range(steps):
                        q = questions[start + j]
                        a = answers[start + j]
                        q_feats = self._question_features(q)
                        interaction_id = q if a == 1 else q + self.numofques

                        if use_random_vectors:
                            interaction[j, :self.embed_dim] = n_vectors[interaction_id]
                        else:
                            interaction[j, interaction_id] = 1

                        if q_feats is not None:
                            if behavior_lookup is not None:
                                interaction[j, -(self.q_feature_dim + behavior_lookup.shape[2]):-behavior_lookup.shape[2]] = q_feats
                            else:
                                interaction[j, -self.q_feature_dim:] = q_feats

                        if behavior_lookup is not None and student_idx < behavior_lookup.shape[0]:
                            b_feats = behavior_lookup[student_idx, start + j, :]
                            interaction[j, -behavior_lookup.shape[2]:] = b_feats

                        if return_kqn_format and j < steps - 1:
                            q_next = questions[start + j + 1]
                            a_next = answers[start + j + 1]
                            next_skills[j][q_next] = 1
                            correctness[j] = a_next
                            mask[j] = True

                    data.append(interaction.tolist())

                    if use_random_vectors:
                        true_labels.append(answers[start:end])

                    if return_kqn_format:
                        in_data_list.append(interaction)
                        next_skills_list.append(next_skills)
                        correctness_list.append(correctness)
                        mask_list.append(mask)
                        seq_len_list.append(steps)

                student_idx += 1

        print('done:', np.array(data).shape)

        if return_kqn_format:
            return {
                'in_data': np.array(in_data_list),
                'next_skills': np.array(next_skills_list),
                'correctness': np.array(correctness_list),
                'mask': np.array(mask_list),
                'seq_len': np.array(seq_len_list)
            }

        if use_random_vectors:
            max_len = max(len(x) for x in true_labels)
            true_labels = [x + [0] * (max_len - len(x)) for x in true_labels]
            return np.array(data), np.array(true_labels)
        else:
            return np.array(data)

    def getTrainData(self, kqn=False):
        print('loading train data...')
        return self.getData(self.train_path, return_kqn_format=kqn,
                            behavior_lookup=self.behavior_train)

    def getTestData(self, kqn=False):
        print('loading test data...')
        return self.getData(self.test_path, return_kqn_format=kqn,
                            behavior_lookup=self.behavior_test)

