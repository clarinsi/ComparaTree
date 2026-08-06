import os
import pandas as pd


# A class that stores the most important results of the analysis. The variables are generally in the form of a
# list [first, second], where first refers to the value of a measure in relation to the first corpus
# being compared, while second refers to the value of a measure in relation to the second corpus being compared.
class ResultContainer:
    def __init__(self):
        # dataset names
        self.dataset_names = ["First", "Second"]

        # basic stats
        self.words = [0, 0]
        self.sents = [0, 0]
        self.meanwords = [0, 0]
        self.stdevwords = [0, 0]

        # lexical diversity measures
        self.mean_ttr = [0, 0]
        self.stdev_ttr = [0, 0]
        self.mean_mtld = [0, 0]
        self.stdev_mtld = [0, 0]

        # POS and deprel proportion analysis
        self.pos_top_4 = ["", ""]
        self.deprel_top_4 = ["", ""]

        # syntactic complexity
        self.mean_mdd = [0, 0]
        self.stdev_mdd = [0, 0]
        self.mean_ndd = [0, 0]
        self.stdev_ndd = [0, 0]

        # n-gram analysis
        self.mean_rf_first = dict()
        self.mean_rf_second = dict()
        self.median_rf_first = dict()
        self.median_rf_second = dict()
        self.mean_ngd_first = dict()
        self.stdev_ngd_first = dict()
        self.mean_ngd_second = dict()
        self.stdev_ngd_second = dict()

        # syntactic diversity
        self.tree_diversity_score = [0, 0]
        self.stdev_tree_diversity_score = [0, 0]
        self.unique_trees = [0, 0]
        self.intersection = 0

        # per-segment values
        self.first_per_segment_df = pd.DataFrame()
        self.second_per_segment_df = pd.DataFrame()


    def addto_seg_values_df(self, header, values_list, dataset):
        if dataset == "first":
            self.first_per_segment_df[header] = values_list
        elif dataset == "second":
            self.second_per_segment_df[header] = values_list
        else:
            print("Please specify a valid dataset")
    

    def export_seg_values_df(self, path, dataset):
        if dataset == "first":
            self.first_per_segment_df.to_csv(path, sep="\t", header=True, index=True)
        elif dataset == "second":
            self.second_per_segment_df.to_csv(path, sep="\t", header=True, index=True)
        else:
            print("Please specify a valid dataset")


# A class that stores the comparison configuration settings
class ComparisonConfig:
    def __init__(self, args):
        # first treebank file
        self.first_file = os.path.normpath(args["first_file"])

        # second treebank file
        self.second_file = os.path.normpath(args["second_file"])

        # output directory
        self.output_dir = os.path.normpath(args["output_dir"])

        # segmentation mode
        self.segmentation_mode = args["segmentation_mode"]

        # randomized segmentation
        self.random_segmentation = args["random_segmentation"]

        # residual segment handling
        self.drop_residual = args["drop_residual_segment"]

        # length of segments that the treebank will be split into
        self.segment_length = args["segment_length"]

        # stark config for the first treebank
        self.stark_config_file = args["stark_config"]

        # characters to ignore when counting and exporting n-grams
        self.ngrams_ignore = [",", ".", "?", "!", "*", "=", "#", "∼", "<", ">", "|", "+", "-", "ˆ", "@", "/", "\\", "§"]

        # list of n for n-grams
        self.ngrams_n_list = [int(x) for x in args["n_grams_n_list"].split(",")]

        # whether or not to export n-gram frequencies
        self.export_n_grams = args["export_n_grams"]

        # n-gram threshold for n-gram stripplot generation
        self.ngram_threshold = 20
        
        # first treebank name
        if not args["first_treebank_name"]:
            self.first_dataset_name = ".".join(os.path.split(self.first_file)[1].split(".")[:-1])
        else:
            self.first_dataset_name = args["first_treebank_name"]
        
        # second treebank name
        if not args["second_treebank_name"]:
            self.second_dataset_name = ".".join(os.path.split(self.second_file)[1].split(".")[:-1])
        else:
            self.second_dataset_name = args["second_treebank_name"]

        # analysis levels
        self.analysis_levels = args["analysis_levels"].split(",")
        for lev in self.analysis_levels:
            if lev not in ["bs", "ld", "tp", "sc", "nd", "sd", "full"]:
                raise Exception("Only the following analysis level abbreviations are permitted: bs – basic level, ld – lexical diversity, tp – tag proportions, sc - syntactic complexity, nd – n-gram diversity, sd – syntactic diversity, full – full analysis")
            
        # settings that aren't exposed publicly (maybe add later as CLI arguments)
        self.export_bootstrapped = False
        self.export_rankfreq_plots = False
        self.export_violin_plots = True
        self.test_normality = True
        self.significance_tests = True
        self.effect_sizes = True
        self.effect_size_ci = True
        self.chisquare_residuals = True
        self.slovenian_results = False   # currently only supported for the tag proportions barchart
