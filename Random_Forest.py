import pandas as pd
import numpy as np

# debug = 0
# data = pd.read_csv("mutationc.csv")
# data.rename(columns={"Unnamed: 0":"Samples"}, inplace=True)

def top_tp_fp(data_branch):
    unlabeled_data = data_branch.copy().drop("Samples", axis=1)
    data2 = data_branch.copy()
    data2.loc[:, "Samples"] = data2.loc[:, "Samples"].str[:1].map(lambda x: (x == "C")+0)
    tp_fp = ((2*unlabeled_data[data2.loc[:, "Samples"] == 1].sum()) - unlabeled_data.sum()).sort_values(ascending=False)
    return(tp_fp)

def top_phi(data_branch):
    unlabeled_data = data_branch.copy().drop("Samples", axis=1)
    data2 = data_branch.copy()
    data2.loc[:, "Samples"] = data2.loc[:, "Samples"].str[:1].map(lambda x: (x == "C")+0)
    #display(unlabeled_data)
    t = unlabeled_data.shape[0]
    t_l = unlabeled_data.sum()
    t_r = unlabeled_data.shape[0] - t_l
    t_l_c = unlabeled_data[data2.loc[:, "Samples"] == 1].sum()
    t_l_nc = t_l - t_l_c
    t_r_c = unlabeled_data[data2.loc[:, "Samples"] == 1].shape[0] - t_l_c
    t_r_nc = t_r - t_r_c
    P_l = t_l / t
    P_r = t_r / t
    PCt_l = t_l_c / t_l
    PNCt_l = t_l_nc / t_l
    PCt_r = t_r_c / t_r
    PNCt_r = t_r_nc / t_r
    Qst = abs(PCt_l-PCt_r) + abs(PNCt_l-PNCt_r)
    PlPr2 = 2*P_l*P_r
    phi = PlPr2*Qst
    table = pd.DataFrame({"n(t_L)":t_l,
                               "n(t_R)":t_r,
                               "n(t_L, C)":t_l_c,
                               "n(t_L, NC)":t_l_nc,
                               "n(t_R, C)":t_r_c,
                               "n(t_R, NC)":t_r_nc,
                               "P_L":P_l,
                               "P_R":P_r,
                               "P(C|t_L)":PCt_l,
                               "P(NC|t_L)":PNCt_l,
                               "P(C|t_R)":PCt_r,
                               "P(NC|t_R)":PNCt_r,
                               "2P_LP_R":PlPr2,
                               "Q":Qst,
                               "phi(s,t)":phi})
    table.sort_values("phi(s,t)", ascending=False, inplace=True)
    #display(table)
    return(table)

def information_gain(data_branch):
    np.seterr(divide = 'ignore')
    unlabeled_data = data_branch.copy().drop("Samples", axis=1)
    data2 = data_branch.copy()
    data2.loc[:, "Samples"] = data2.loc[:, "Samples"].str[:1].map(lambda x: (x == "C")+0)
    t = unlabeled_data.shape[0]
    t_l = unlabeled_data.sum()
    t_r = unlabeled_data.shape[0] - t_l
    t_c = unlabeled_data[data2.loc[:, "Samples"] == 1].shape[0]
    t_nc = t - t_c
    t_l_c = unlabeled_data[data2.loc[:, "Samples"] == 1].sum()
    t_l_nc = t_l - t_l_c
    t_r_c = unlabeled_data[data2.loc[:, "Samples"] == 1].shape[0] - t_l_c
    t_r_nc = t_r - t_r_c
    P_l = t_l / t
    P_r = t_r / t
    PCt_l = t_l_c / t_l
    PNCt_l = t_l_nc / t_l
    PCt_r = t_r_c / t_r
    PNCt_r = t_r_nc / t_r
    p_ct = t_c / t
    p_nct = t_nc / t
    lg_p_ct = 0 if p_ct == 0 else np.log2(p_ct)
    lg_p_nct = 0 if p_nct == 0 else np.log2(p_nct)
    Ht = -(p_ct*lg_p_ct + p_nct*lg_p_nct)
    lg_pl_ct = np.log2(PCt_l)
    lg_pl_ct.replace(-np.inf, 0, inplace=True)
    lg_pl_nct = np.log2(PNCt_l)
    lg_pl_nct.replace(-np.inf, 0, inplace=True)
    lg_pr_ct = np.log2(PCt_r)
    lg_pr_ct.replace(-np.inf, 0, inplace=True)
    lg_pr_nct = np.log2(PNCt_r)
    lg_pr_nct.replace(-np.inf, 0, inplace=True)
    Ht_l = -(PCt_l*lg_pl_ct + PNCt_l*lg_pl_nct)
    Ht_r = -(PCt_r*lg_pr_ct + PNCt_r*lg_pr_nct)
    Hst = (P_l*Ht_l) + (P_r*Ht_r)
    gains = Ht - Hst
    table = pd.DataFrame({"n(t_L)":t_l,
                               "n(t_R)":t_r,
                               "n(t_L, C)":t_l_c,
                               "n(t_L, NC)":t_l_nc,
                               "n(t_R, C)":t_r_c,
                               "n(t_R, NC)":t_r_nc,
                               "P_L":P_l,
                               "P_R":P_r,
                               "H(s,t)":Hst,
                               "H(t)":Ht,
                               "gain(s)":gains})
    table.sort_values("gain(s)", ascending=False, inplace=True)
    np.seterr(divide = 'warn')
    return(table)

def group_samples(data_branch, feature):
    g_a = data_branch[data_branch.loc[:, feature] == 1].loc[:, "Samples"].values
    g_b = data_branch[data_branch.loc[:, feature] == 0].loc[:, "Samples"].values
    return([g_a, g_b])

def feature_selection(data, num_features, random_state=None):
    unlabeled_data = data.copy().drop("Samples", axis=1)
    features = unlabeled_data.sample(num_features, random_state=random_state, axis=1).columns
    new_data = data.copy()
    new_data = new_data[np.append("Samples", features)]
    return new_data

def make_tree(data, feature_tree, split_criteria, bootstrap_size=0, curr=0):
    data_to_use = data.copy()
    if (bootstrap_size != 0):
        data_to_use = feature_selection(data_to_use, bootstrap_size)
    next = (curr+1)*2
    f = split_criteria(data_to_use).index[0]
    feature_tree[curr] = f
    # print("HERE")
    # print(f)
    group_a, group_b = group_samples(data, f)

    if (len(group_a)==0):
        feature_tree[curr] = 0
        return
    elif (len(group_b)==0):
        feature_tree[curr] = 1
        return
    else:
        group_a_table = data[data.loc[:, "Samples"].isin(group_a)].drop(f, axis=1)
        group_b_table = data[data.loc[:, "Samples"].isin(group_b)].drop(f, axis=1)

        if (next >= (len(feature_tree)-1)/2):
            #print(f"next={next}")
            # display(group_a_table)
            # display(group_b_table)
            a_class = 1 if sum(group_a_table.loc[:, "Samples"].str[:1].map(lambda x: (x == "C")+0))/group_a_table.shape[0] >= 0.5 else 0
            b_class = 1 if sum(group_b_table.loc[:, "Samples"].str[:1].map(lambda x: (x == "C")+0))/group_b_table.shape[0] >= 0.5 else 0
            feature_tree[next-1] = a_class
            feature_tree[next] = b_class
            return
        else:
            make_tree(group_a_table, feature_tree, split_criteria, bootstrap_size, next-1)
            make_tree(group_b_table, feature_tree, split_criteria, bootstrap_size, next)

def feature_classification (sample_features, feature_tree, curr=0):
    c = sample_features.loc[feature_tree[curr]]
    next = ((curr+1)*2)-c
    if (next < (len(feature_tree)-1)/2 and feature_tree[next] != ""):
        c = feature_classification(sample_features, feature_tree, next)
    return(c)

def majority_classification(sample_features, feature_tree, curr=0):
    #print(f"curr={curr}")
    #print(f"Current feature: {feature_tree[curr]}")
    if (feature_tree[curr] == 0 or feature_tree[curr] == 1):
        return(feature_tree[curr])
    c = sample_features.loc[feature_tree[curr]]
    next = ((curr+1)*2)-c
    #print(f"next={next}")
    if (next < (len(feature_tree)-1)/2 and feature_tree[next] != ""):
        c = majority_classification(sample_features, feature_tree, next)
        return(c)
    else:
        #print(f"Classification to return: {feature_tree[next]}")
        return(feature_tree[next])
    
def class_conf (data_table, feature_tree, class_method):
    conf = np.array([[0, 0], [0, 0]])
    for sample in data_table.loc[:, "Samples"].values:
        sample_ser = data_table[data_table.loc[:, "Samples"] == sample].drop("Samples", axis=1).squeeze(axis=0)
        guess = class_method(sample_ser, feature_tree)
        #print(f"Sample {sample} guessed as {guess}")
        real = (sample[:1] == "C")+0
        conf[real][guess] += 1
    return conf

def evaluate (data_table, feature_tree, class_method):
    [tn, fp], [fn, tp] = class_conf(data_table, feature_tree, class_method)
    p = tp+fn
    n = tn+fp
    accuracy = (tp+tn)/(p+n)
    sensitivity = tp/p
    specificity = tn/n
    precision = tp/(tp+fp)
    miss_rate = fn/p
    false_discovery_rate = fp/(tp+fp)
    false_omission_rate = fn/(tn+fn)
    return(tn, fp, fn, tp, accuracy, sensitivity, specificity, precision, miss_rate, false_discovery_rate, false_omission_rate)

def bootstrap_data(data, random_state=None):
    bootstrapped = data.copy().sample(frac=1, random_state=random_state, replace=True)
    return bootstrapped

class Decision_Tree:
    def __init__(self, data, depth=3, n_folds=3, random_state=None):
        self.data = data
        self.shuffled_data = data
        self.feature_trees = np.empty((n_folds, 2**(depth)-1), dtype=object)
        self.n_folds = n_folds
        self.random_state = random_state

    def create_tree(self, split_func, bootstrap_size=0):
        if not (self.n_folds == 1):
            self.shuffled_data = self.data.copy().sample(frac=1, random_state=self.random_state)
            num_samples = self.shuffled_data.shape[0]
            rem = np.mod(num_samples, self.n_folds)
            start = 0
            for i in np.arange(self.n_folds):
                chunk_size = (int)(np.ceil(num_samples/self.n_folds)) if i < rem else (int)(np.floor(num_samples/self.n_folds))
                print(f"CHUNK_SIZE: {chunk_size}")
                end = start+chunk_size
                testing_data = self.shuffled_data[start:end]
                if (debug):
                    print(f"i={i}")
                    print(f"chunk_size={chunk_size}")
                    print(testing_data.index)
                training_data = self.shuffled_data.drop(testing_data.index)
                make_tree(training_data, self.feature_trees[i], split_func)
                start = end
        else:
            make_tree(self.data, self.feature_trees[0], split_func, bootstrap_size)
    
    def evaluate_tree(self, class_func):
        # print("===== Trees =====")
        # print(self.feature_trees)
        eval = np.empty(11, dtype=float)
        num_samples = self.shuffled_data.shape[0]
        rem = np.mod(num_samples, self.n_folds)
        start = 0
        for i in np.arange(self.n_folds):
            chunk_size = (int)(np.ceil(num_samples/self.n_folds)) if i < rem else (int)(np.floor(num_samples/self.n_folds))
            end = start+chunk_size
            testing_data = self.shuffled_data[start:end]
            #print("Beginning evaluation")
            eval += evaluate(testing_data, self.feature_trees[i], class_func)
            #print(f"Evaluation #{i} complete")
            start = end
        print("===== AVERAGE EVALUATION METRICS =====")
        eval = eval / self.n_folds
        tn, fp, fn, tp, accuracy, sensitivity, specificity, precision, miss_rate, false_discovery_rate, false_omission_rate = eval
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)
        print("Accuracy:", accuracy)
        print("Sensitivity:", sensitivity)
        print("Specificity:", specificity)
        print("Precision:", precision)
        print("Miss Rate:", miss_rate)
        print("False Discovery Rate:", false_discovery_rate)
        print("False Omission Rate:", false_omission_rate)

class Random_Forest:
    def __init__(self, data, depth=3, bootstrap_size='sqrt', num_trees=10):
        self.data = data
        self.depth = depth
        self.num_trees = num_trees
        self.bootstrap_size = (int)(np.floor(np.sqrt(data.shape[1]))) if bootstrap_size=='sqrt' else bootstrap_size
        self.forest = np.empty(num_trees, dtype=Decision_Tree)
        self.oob_sets = np.empty(num_trees, dtype=object)
        self.root_split = {}
        self.child_split = {}

    def create_forest(self, split_func):
        for i in np.arange(self.num_trees):
            bootstrapped = bootstrap_data(self.data)
            self.oob_sets[i] = self.data[~self.data.loc[:, "Samples"].isin(bootstrapped.loc[:, "Samples"].unique())]
            dt = Decision_Tree(bootstrapped, depth=self.depth, n_folds=1)
            dt.create_tree(split_func, self.bootstrap_size)
            self.forest[i] = dt
            #print(dt.feature_trees[0])
            self.root_split[dt.feature_trees[0][0]] = (self.root_split[dt.feature_trees[0][0]] + 1) if dt.feature_trees[0][0] in self.root_split else 1
            self.child_split[dt.feature_trees[0][1]] = (self.child_split[dt.feature_trees[0][1]] + 1) if dt.feature_trees[0][1] in self.child_split else 1
            self.child_split[dt.feature_trees[0][2]] = (self.child_split[dt.feature_trees[0][2]] + 1) if dt.feature_trees[0][2] in self.child_split else 1
            # if (np.mod(i, 50) == 0):
            #     print(f"Finished tree {i}")

    def summary(self):
        print("--- FEATURES USED TO SPLIT ROOT ---")
        print(pd.Series(self.root_split).sort_values(ascending=False))
        print("\n--- FEATURES USED TO SPLIT CHILDREN ---")
        print(pd.Series(self.child_split).sort_values(ascending=False))
        print("\n--- OUT-OF-BAG DATASET SIZES ---")
        print(list(map(lambda x: len(x), self.oob_sets)))
        print(f"AVERAGE: {np.average(list(map(lambda x: len(x), self.oob_sets)))}")
    
    def classify(self, sample, classification_method=majority_classification):
        sample_ser = self.data[self.data.loc[:, "Samples"] == sample].drop("Samples", axis=1).squeeze(axis=0)
        guesses = [0, 0]
        for tree in self.forest:
            #print(f"CURRENT TREE: {tree.feature_trees[0]}")
            guesses[classification_method(sample_ser, tree.feature_trees[0])] += 1
        return guesses
    
    def evaluate_forest(self, sample_list, classification_method=majority_classification):
        conf = np.array([[0, 0], [0, 0]])
        for i in sample_list:
            guesses = self.classify(i, classification_method)
            guess = (guesses[1] > guesses[0]) + 0
            real = (i[:1] == "C")+0
            #print(f"REAL={real}, GUESS={guess}")
            conf[real][guess] += 1
            # if (np.mod(i, 50) == 0):
            #     print(f"Evaluated sample {i}")
        [tn, fp], [fn, tp] = conf
        p = tp+fn
        n = tn+fp
        accuracy = (tp+tn)/(p+n)
        sensitivity = tp/p
        specificity = tn/n
        precision = tp/(tp+fp)
        miss_rate = fn/p
        false_discovery_rate = fp/(tp+fp)
        false_omission_rate = fn/(tn+fn)
        print("===== FOREST EVALUATION METRICS =====")
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)
        print("Accuracy:", accuracy)
        print("Sensitivity:", sensitivity)
        print("Specificity:", specificity)
        print("Precision:", precision)
        print("Miss Rate:", miss_rate)
        print("False Discovery Rate:", false_discovery_rate)
        print("False Omission Rate:", false_omission_rate)