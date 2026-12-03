import argparse
import sys
import os
import glob
import logging
import time
import math
import pickle

# logging.disable(logging.WARNING)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import os
import shutil
import random
import collections

import warnings
warnings.filterwarnings("ignore")

from config import *
sys.path.append(lib_dir)
sys.path.append(scripts_dir)
from my_log import *
from utils import *
from prepare_loops import *
from partial_pdb_generator import *
from cif import *
from image_utils import *

from GVP_GINE_model_train import *
# from GVP_GINE_model_train_crossfold import *
from GVP_GIN_feature_gen import *
from unsupervised_clustering import *
from unsupervised_subclustering import *

from cal_cluster_num import *
from generate_all_pair_values import *
from calc_qscore import *

from alignment_generator import *
from superimposition_generator import *




def main():

    process_start_time = time.time()
    parser = argparse.ArgumentParser(description='Cluster RNA motifs based on structural similarity')

    # Graph generating input params
    parser.add_argument('-i1', nargs='?', default='Train_motif_location_IL_input_PDB.csv', const='Train_motif_location_IL_input_PDB.csv', help="Input file containing training motif locations. Default:'Train_motif_location_IL_input_PDB.csv'.")
    parser.add_argument('-i2', nargs='?', default='Unknown_motif_location_IL_input_PDB.csv', const='Unknown_motif_location_IL_input_PDB.csv', help="Input file containing motif candidate locations. Default:'Unknown_motif_location_IL_input_PDB.csv'.")
    parser.add_argument('-o', nargs='?', default='output/', const='output/', help="Path to the output files. Default: 'output/'.")
    parser.add_argument('-e', nargs='?', default='0', const='5', help="Number of extended residues beyond loop boundary to generate the loop.cif file. Default: 0.")
    parser.add_argument('-d', nargs='?', default='web', const='web', help="Use 'tool' to generate annotation from DSSR tool, else use 'web' to generate annotation from DSSR website. Default: 'web'.")
    parser.add_argument('-idt', nargs='?', default='pdb', const='pdb', help="Use 'fasta' if input motif index type is FASTA, else use 'pdb' if input motif index type is PDB. Default: 'pdb'.")

    # GIN model run and clustering input params
    parser.add_argument('-t', nargs='?', default=True, const=False, help="Trains the model if t = True, else uses the previously trained model weight. To set the parameter to False just use '-t'. Default: True.")
    parser.add_argument('-w', nargs='?', default='1', const='1', help="Use '1' to save the new model weight, otherwise, use '0'. Default: '1'.")
    parser.add_argument('-val', nargs='?', default='0.064', const='0.064', help="Set the percentage of validation data. Default: '0.064'.")
    parser.add_argument('-test', nargs='?', default='0.063', const='0.063', help="Set the percentage of test data. Default: '0.063'.")
    parser.add_argument('-f', nargs='?', default=True, const=False, help="Generates features for unknown motifs if True, else uses the previously generated features. To set the parameter to False just use '-f'. Default: True.")
    parser.add_argument('-c', nargs='?', default=True, const=False, help="Generates cluster output if True, else uses the previously generated clustering output. To set the parameter to False just use '-c'. Default: True.")
    parser.add_argument('-sc', nargs='?', default=True, const=False, help="Generates subcluster output if True, else uses the previously generated subcluster output. To set the parameter to False just use '-sc'. Default: True.")
    parser.add_argument('-k', nargs='?', default='2000', const='2000', help="Define the number of clusters (value of K) to be generated. Default: 2000.")
    parser.add_argument('-sd', nargs='?', default='3', const='3', help="Define the distance threshold for subclustering. Default: 3.")


    #New Code
    parser.add_argument('-s', nargs='?', default=False, const=True, help="Determine number of clusters (val of K) using Silhoutte score if True. Default: False.")
    parser.add_argument('-kmax', nargs='?', default='2500', const='2500', help="Define the number of maximum clusters (value of K) for calculating Silhoutte score. Default: 400.")
    parser.add_argument('-kmin', nargs='?', default='200', const='200', help="Define the number of clusters (value of K) for calculating Silhoutte score. Default: 2.")
    parser.add_argument('-kinc', nargs='?', default='50', const='50', help="Define the number of cluster (value of K) increment for calculating Silhoutte score between kmax and kmin. Default: 50.")

    # Q-score generation params
    parser.add_argument('-q', nargs='?', default=False, const=True, help="If True, generates Q-score for output subclusteres. Default: False.")
    parser.add_argument('-qt', nargs='?', default='5', const='5', help="Define the value of Q-score threshold for identifying new RNA motifs. Default: 5.")
    parser.add_argument('-R', nargs='?', default='5', const='5', help="Define the value of recurrence threshold R for identifying new RNA motifs. Default: 5.")

    # pymol image generation params
    parser.add_argument('-p', nargs='?', default=False, const=True, help="If True, generates PyMOL images for output subclusteres. Default: False.")

    # reading existing annotation files
    parser.add_argument('-pickle', nargs='?', default=False, const=True, help="If True, reads previously generated alignment data from pickle files. Default: False.")

    # cleaning up existing directories for a run using new input data
    parser.add_argument('-clean', nargs='?', default=False, const=True, help="If True, removes train and cadidate data directories (required for a run using new input data). Default: False.")
    # parser.add_argument('-anno', nargs='?', default=False, const=True, help="If True, reads previously generated alignment data from pickle files. Default: False.")

    try:
        args = parser.parse_args()
    except Exception as e:
        parser.print_help()
        sys.exit()

    user_input_fname1 = args.i1
    user_input_fname2 = args.i2
    use_loop_name_in_graph_fname = False
    loop_cif_extension = int(args.e)
    output_path = args.o
    dssr_type = args.d
    input_index_type = args.idt
    train_model = args.t
    save_par = args.w
    val_par = float(args.val)
    test_par = float(args.test)
    gen_feature = args.f
    cluster = args.c
    subcluster = args.sc
    CLUSTER_NO = int(args.k)
    Subclus_distance_threshold = float(args.sd)
    calc_sil_score = args.s
    kmax = int(args.kmax)
    kmin = int(args.kmin)
    kinc = int(args.kinc)
    qscore = args.q
    qscore_threshold = float(args.qt)
    R_val = int(args.R)
    generate_images = args.p
    previous_graph_file_reused = args.pickle
    clean_directory = args.clean
    # anno_par = args.anno

    ### calculate val_percen and test_percen values
    test_percen = 1 - test_par
    val_percen = 1 - val_par - test_par
    alignment_tool1 = 'scanx'
    alignment_tool2 = 'tmalign'

    ### create output directory
    root_dir = os.getcwd()
    output_path = os.path.join(root_dir, output_path)
    create_directory(output_path)
    partial_pdbx_dir = os.path.join(data_dir, 'pdbx_extracted_ext' + str(loop_cif_extension))
    input_fname = os.path.join(output_path, 'temp/Subcluster_output.in')
    input_fname_base = os.path.basename(input_fname)
    graphs_and_pickles_dir = os.path.join(data_dir, 'graphs_and_pickles')
    create_directory(graphs_and_pickles_dir)
    alignment_dir = os.path.join(data_dir, 'alignments')
    alignment_dir1 = os.path.join(alignment_dir, alignment_tool1)
    alignment_dir2 = os.path.join(alignment_dir, alignment_tool2)   

    cleanup_directories_for_next_run(train_data_path, candidate_data_path, partial_pdbx_dir, alignment_dir2, graphs_and_pickles_dir, clean_directory, output_path)

    known_motif_family_list = prepare_data_and_generate_graphs(user_input_fname1, train_data_path, partial_pdbx_dir, loop_cif_extension, use_loop_name_in_graph_fname, dssr_type, input_index_type)
    logger.info('Graph generation for training complete.')
    unknown_motif_family_list = prepare_data_and_generate_graphs(user_input_fname2, candidate_data_path, partial_pdbx_dir, loop_cif_extension, use_loop_name_in_graph_fname, dssr_type, input_index_type)
    logger.info('Graph generation for input motifs complete.')
       
    
    ### Train the model
    print('')
    if train_model:
        print('Training GIN model...\n')
        run_model(train_data_path, output_path, known_motif_family_list, save_par, val_percen, test_percen)
    else:
        print('Using model weight from previously trained model...\n')

    ### Generate features for unknown motifs
    if gen_feature:
        print('Generating features for unknown motifs...\n')
        generate_feature(candidate_data_path, unknown_motif_family_list, output_path, input_index_type)
    else:
        print('Using previously generated feature sets for unknown motifs...\n')
          
    ### Cluster unknown motifs
    if cluster:
        print('Clustering unknown motifs...')
        
        # Calculating Optimal value of K based on silhoutte score and SMCR
        if calc_sil_score:
            CLUSTER_NO = determine_cluster_no(kmin, kmax, kinc, unknown_motif_family_list, output_path)
            print("Selected value of K: ", CLUSTER_NO, ". Generating ", CLUSTER_NO, " clusters.")

        run_kmeans(unknown_motif_family_list, CLUSTER_NO, output_path)
    else:
        print('Using previously clustered unknown motifs output...')
    print('')


    ### Subcluster unknown motifs
    if subcluster:
        print('Subclustering unknown motifs...\n')
        run_subclustering(CLUSTER_NO, unknown_motif_family_list, output_path, input_index_type, Subclus_distance_threshold)
    else:
        print('Using previously subclustered unknown motifs output...')
    print('')  


    SUBCLUSTER_NO = 0 
    directories1 = ()
    directories2 = ()
    clusters = {}
    
    ## Generate alignment
    if qscore == True or generate_images == True:
        print('Generating alignment using Scanx and TM-align...\n')
        clusters, loop_node_list_str, SUBCLUSTER_NO, directories1, directories2, alignment_data1, alignment_data2, rmsd_data_dict1, rmsd_data_dict2, superimposition_output_dir1, superimposition_output_dir2, subfamilies_dir1, subfamilies_dir2, pymol_session_dir1, pymol_session_dir2, superimposition_details_dir1, superimposition_details_dir2 = generate_alignment_scanx_tmalign(input_fname, input_fname_base, output_path, data_dir, input_index_type, loop_cif_extension, partial_pdbx_dir, alignment_tool1, alignment_tool2, alignment_dir1, alignment_dir2, graphs_and_pickles_dir, previous_graph_file_reused)
       

    ### Generate qscore for each subcluster
    if qscore == True:
        print('Generating Q-score for each subcluster...')
        generate_all_pair_values(clusters, partial_pdbx_dir, input_index_type, output_path)
        print('Generating final Q-score.\n')
        calc_qscore_for_each_subcluster(SUBCLUSTER_NO, output_path)
        identify_new_motifs(qscore_threshold, R_val, output_path)

    ### Generate images for each subcluster
    if generate_images == True:
        print('Generating images for each subcluster...\n')
        generate_image_create_directory(output_path, alignment_tool1, alignment_tool2, clusters, loop_node_list_str, generate_images, directories1, directories2, alignment_data1, alignment_data2, rmsd_data_dict1, rmsd_data_dict2, input_index_type, superimposition_output_dir1, superimposition_output_dir2, subfamilies_dir1, subfamilies_dir2, pymol_session_dir1, pymol_session_dir2, superimposition_details_dir1, superimposition_details_dir2)

    delete_directory(os.path.join(output_path, 'temp'))
    logger.info('Process complete.')
    logger.info('\nTotal time taken: ' + str(round((time.time() - process_start_time), 3)) + ' seconds.\n')


def generate_image_create_directory(output_path, alignment_tool1, alignment_tool2, clusters, loop_node_list_str, generate_images, directories1, directories2, alignment_data1, alignment_data2, rmsd_data_dict1, rmsd_data_dict2, input_index_type, superimposition_output_dir1, superimposition_output_dir2, subfamilies_dir1, subfamilies_dir2, pymol_session_dir1, pymol_session_dir2, superimposition_details_dir1, superimposition_details_dir2):

    generate_subfamilies = False
    draw_figures = generate_images
    filter_cluster = False
    set_view_manually = False
    show_extended_loop = True
    is_alignment_from_user = False
    user_input_fname = ''
    removable_text_file_list = []

    # ScanX
    superimposition_output_subdir1 = ''
    generate_superimposition_images(clusters, loop_node_list_str, alignment_data1, rmsd_data_dict1, draw_figures, filter_cluster, set_view_manually, show_extended_loop, is_alignment_from_user, user_input_fname, removable_text_file_list, directories1, superimposition_output_subdir1, generate_subfamilies, input_index_type)


    # TM-align
    superimposition_output_subdir2 = ''
    generate_superimposition_images(clusters, loop_node_list_str, alignment_data2, rmsd_data_dict2, draw_figures, filter_cluster, set_view_manually, show_extended_loop, is_alignment_from_user, user_input_fname, removable_text_file_list, directories2, superimposition_output_subdir2, generate_subfamilies, input_index_type)

    # ScanX
    cleanup_images(superimposition_output_dir1, subfamilies_dir1)
    cleanup_output_directories(removable_text_file_list, superimposition_output_dir1, subfamilies_dir1, superimposition_details_dir1, pymol_session_dir1, draw_figures)
    time_consuming_info_filelist = glob.glob(os.path.join(root_dir, 'log_time_consuming_aligns_job*.txt'))
    for file in time_consuming_info_filelist:
        os.remove(file)

    # TM-align
    cleanup_images(superimposition_output_dir2, subfamilies_dir2)
    cleanup_output_directories(removable_text_file_list, superimposition_output_dir2, subfamilies_dir2, superimposition_details_dir2, pymol_session_dir2, draw_figures)
    time_consuming_info_filelist = glob.glob(os.path.join(root_dir, 'log_time_consuming_aligns_job*.txt'))
    for file in time_consuming_info_filelist:
        os.remove(file)

def generate_alignment_scanx_tmalign(input_fname, input_fname_base, output_path, data_dir, input_index_type, loop_cif_extension, partial_pdbx_dir, alignment_tool1, alignment_tool2, alignment_dir1, alignment_dir2, graphs_and_pickles_dir, previous_graph_file_reused):
    
    # Scanx
    superimposition_output_dir1 = os.path.join(output_path, 'subcluster_images', alignment_tool1)
    create_directory(superimposition_output_dir1)
    subfamilies_dir1 = os.path.join(superimposition_output_dir1, 'subcluster_superimposed_images')
    create_directory(subfamilies_dir1)
    superimposition_details_dir1 = os.path.join(superimposition_output_dir1, 'superimposition_details')
    subfamily_details_dir1 = os.path.join(superimposition_output_dir1, 'subcluster_motif_images')
    create_directory(subfamily_details_dir1)
    pymol_session_dir1 = os.path.join(superimposition_output_dir1, 'pymol_sessions')
    create_directory(pymol_session_dir1)

    # TM-align
    superimposition_output_dir2 = os.path.join(output_path, 'subcluster_images', alignment_tool2)
    create_directory(superimposition_output_dir2)
    subfamilies_dir2 = os.path.join(superimposition_output_dir2, 'subcluster_superimposed_images')
    create_directory(subfamilies_dir2)
    superimposition_details_dir2 = os.path.join(superimposition_output_dir2, 'superimposition_details')
    subfamily_details_dir2 = os.path.join(superimposition_output_dir2, 'subcluster_motif_images')
    create_directory(subfamily_details_dir2)
    pymol_session_dir2 = os.path.join(superimposition_output_dir2, 'pymol_sessions')
    create_directory(pymol_session_dir2)

    # formatting cluster output
    SUBCLUSTER_NO = preprocess_subcluster_output(output_path) 

    clusters = {}
    fp_input = open(input_fname)
    loop_list = csv_to_list(fp_input.readlines())
    fp_input.close()

    # loop_count = 0
    for item in loop_list:
        if len(item) >= 2:
            # families[item[0]] = map(lambda x: str(strToNode(x)), item[1:]) # item[1:]
            clusters[item[0]] = item[1:]

    if input_index_type == 'pdb':
        clusters = convert_a_cluster_from_PDB_to_FASTA(clusters)
        for cluster_id in clusters:
            clusters[cluster_id] = list(map(lambda x: str(strToNode(x)), clusters[cluster_id]))

    loop_node_list_str = []
   
    for cluster_id in clusters:
        loops = clusters[cluster_id]
        for loop in loops:
            loop = str(strToNode(loop))
            loop_node_list_str.append(loop)
    loop_node_list_str = sorted(list(set(loop_node_list_str)))

    
    generate_alignments = True

    if generate_alignments == True:

        is_alignment_from_user = False
      
        prepare_executables()

        # ScanX
        get_alignment_files(alignment_dir1, alignment_tool1, clusters, loop_node_list_str, is_alignment_from_user, output_path)
        print("Loops with segmant fault (for scanx):", problematic_scanx_alignments)

        new_clusters = {}
        for cluster_id in clusters:
            new_loops = []
            for lp in clusters[cluster_id]:
                if strToNode(lp) not in problematic_scanx_alignments:
                    new_loops.append(lp)
            if len(new_loops) > 0:
                new_clusters[cluster_id] = new_loops

        clusters = copy.deepcopy(new_clusters)


        directories1 = (partial_pdbx_dir, subfamilies_dir1, subfamily_details_dir1, superimposition_output_dir1, superimposition_details_dir1, pymol_session_dir1)
        all_alignment_files_found = generate_best_alignment_data(input_fname_base, graphs_and_pickles_dir, alignment_dir1, alignment_tool1, clusters)
        alignment_data1, rmsd_data_dict1 = load_alignment_and_rmsd_data(clusters, loop_node_list_str, input_fname_base, partial_pdbx_dir, alignment_dir1, alignment_tool1, graphs_and_pickles_dir, previous_graph_file_reused)
       
        if alignment_tool2 == 'tmalign' and loop_cif_extension > 0:
            partial_pdbx_dir0 = os.path.join(data_dir, 'pdbx_extracted_ext0')
            create_directory(partial_pdbx_dir0)
            prepare_partial_pdbs(partial_pdbx_dir0, loop_node_list_str, 0)

        # clusters, filtered_count = filter_loops_containing_HETATM(clusters, partial_pdbx_dir)
        # logger.info(str(filtered_count) + ' loops are filtered due to having HETATM.')

        # TM-align
        get_alignment_files(alignment_dir2, alignment_tool2, clusters, loop_node_list_str, is_alignment_from_user, output_path)
        print("Loops having missing alignments for TM-align: ", problematic_tmalign_loops)

        directories2 = (partial_pdbx_dir, subfamilies_dir2, subfamily_details_dir2, superimposition_output_dir2, superimposition_details_dir2, pymol_session_dir2)
        all_alignment_files_found = generate_best_alignment_data(input_fname_base, graphs_and_pickles_dir, alignment_dir2, alignment_tool2, clusters)
        alignment_data2, rmsd_data_dict2 = load_alignment_and_rmsd_data(clusters, loop_node_list_str, input_fname_base, partial_pdbx_dir, alignment_dir2, alignment_tool2, graphs_and_pickles_dir, previous_graph_file_reused)

        return clusters, loop_node_list_str, SUBCLUSTER_NO, directories1, directories2, alignment_data1, alignment_data2, rmsd_data_dict1, rmsd_data_dict2, superimposition_output_dir1, superimposition_output_dir2, subfamilies_dir1, subfamilies_dir2, pymol_session_dir1, pymol_session_dir2, superimposition_details_dir1, superimposition_details_dir2
        
def prepare_data_and_generate_graphs(user_input_fname, output_dir, partial_pdbx_dir, loop_cif_extension, use_loop_name_in_graph_fname, dssr_type, input_index_type):

    input_fname = os.path.join(data_dir, user_input_fname)
    input_fname_base = os.path.basename(input_fname)

    print('')
    logger.info('Reading input from ' + input_fname[base_path_len:])
    print('')

    families = {}
    fp_input = open(input_fname)
    loop_list = csv_to_list(fp_input.readlines())
    fp_input.close()

    loop_count = 0
    for item in loop_list:
        if len(item) > 1:
            # families[item[0]] = map(lambda x: str(strToNode(x)), item[1:]) # item[1:]
            families[item[0]] = item[1:]

    prepare_data(families, dssr_type)
    if input_index_type == 'pdb':
        families = convert_a_cluster_from_PDB_to_FASTA(families)
        for family_id in families:
            families[family_id] = list(map(lambda x: str(strToNode(x)), families[family_id]))


        # #### To save FASTA index from PDB index #####
        # fp = open('clusters_ML_FASTA.csv', 'w')
        # for fam_id in families:
        #     fp.write(fam_id+',')
        #     fp.write(','.join(families[fam_id]))
        #     fp.write('\n')
        # fp.close()
        # sys.exit()
        # #### To save FASTA index from PDB index #####


    ##### To save PDB index from FASTA index #####
    # if input_index_type == 'fasta':
    #     families = convert_a_cluster_from_FASTA_to_PDB(families)
    #     for family_id in families:
    #         families[family_id] = list(map(lambda x: str(x), families[family_id]))

    #     #fp = open('Unknown_motif_location_ML_input_PDB.csv', 'w')
    #     fp = open('IL_loops_FASTA_3.364.csv', 'w')
        
    #     for fam_id in families:
    #         fp.write(fam_id+',')
    #         fp.write(','.join(families[fam_id]))
    #         fp.write('\n')
    #     fp.close()
    #     sys.exit()
    ##### To save PDB index from FASTA index #####
    
    loop_count = 0
    loop_node_list_str = []
    for family_id in families:
        loops = families[family_id]
        loop_count += len(loops)
        for loop in loops:
            loop = str(strToNode(loop))
            loop_node_list_str.append(loop)
    
    duplicates = [item for item, count in collections.Counter(loop_node_list_str).items() if count > 1]
    if len(duplicates) > 0:
        print('duplicates:')
        print(duplicates)

    loop_node_list_str = sorted(list(set(loop_node_list_str)))

    prepare_loop_files(loop_node_list_str)    #chkd
    prepare_partial_pdbs(partial_pdbx_dir, loop_node_list_str, loop_cif_extension)

    f = open(input_fname + ".pickle","wb")
    pickle.dump(families, f)
    f.close()

    motif_family_list = generate_graphs_for_loops(user_input_fname, families, partial_pdbx_dir, output_dir, use_loop_name_in_graph_fname)
    return motif_family_list

def cleanup_directories_for_next_run(train_data_path, candidate_data_path, partial_pdbx_dir, alignment_dir2, graphs_and_pickles_dir, clean_directory,  output_path):
    
    if clean_directory:
        delete_directory(train_data_path)
        delete_directory(candidate_data_path)
        delete_directory(train_dt_path)
        delete_directory(candidate_dt_path)
        delete_directory(partial_pdbx_dir)
        # delete_directory(alignment_dir1)
        # delete_directory(alignment_dir2)

    # delete_directory(subcluster_images)
    remove_all_from_dir(os.path.join(output_path, 'subcluster_images', 'scanx'))
    remove_all_from_dir(os.path.join(output_path, 'subcluster_images', 'tmalign'))

    tmalign_pickle_file1 = os.path.join(graphs_and_pickles_dir, 'tmalign_alignment_data_Subcluster_output.in.pickle2')
    tmalign_pickle_file2 = os.path.join(graphs_and_pickles_dir, 'tmalign_rmsd_data_Subcluster_output.in.pickle2')
    tmalign_graph_file = os.path.join(graphs_and_pickles_dir, 'Subcluster_output.in_tmalign.z.graph')

    if (sys.version_info >= (3, 0)):
        tmalign_pickle_file1 = os.path.join(graphs_and_pickles_dir, 'tmalign_alignment_data_Subcluster_output.in.pickle3')
        tmalign_pickle_file2 = os.path.join(graphs_and_pickles_dir, 'tmalign_rmsd_data_Subcluster_output.in.pickle3')

    if os.path.exists(tmalign_pickle_file1):
        os.remove(tmalign_pickle_file1)
    if os.path.exists(tmalign_pickle_file2):
        os.remove(tmalign_pickle_file2)   
    if os.path.exists(tmalign_graph_file):
        os.remove(tmalign_graph_file)

def get_simplified_index(index_dict, index):
    if index not in index_dict:
        index_dict[index] = len(index_dict)

    return index_dict[index], index_dict

def distance_3d(x1, y1, z1, x2, y2, z2):
    d = math.sqrt(math.pow(x2 - x1, 2) + math.pow(y2 - y1, 2) + math.pow(z2 - z1, 2)* 1.0)
    # print("Distance is ")
    # print(d)
    return d

def get_three_letter_string_for_bp(interaction, orientation):
    return orientation[0] + ''.join(interaction.split('/'))

def get_reversed_interaction(interaction, interaction_type):
    if interaction_type == 'bp':
        return interaction[0] + interaction[1:][::-1]
    elif interaction_type == 'stack':
        if interaction == 'upward':
            return 'downward'
        elif interaction == 'downward':
            return 'upward'
        elif interaction == 'inward':
            # return 'outward'
            return interaction
        elif interaction == 'outward':
            # return 'inward'
            return interaction
        else:
            logger.error('Invalid stack interaction')
            sys.exit()
    else:
        # logger.error('Invalid interaction type')
        sys.exit()

def load_loop_data(loop):
    
    loop_fn = os.path.join(loop_dir, loop.replace(':', '_') + '.smf')
    fp = open(loop_fn)
    lines = fp.readlines()
    fp.close()

    sequence = lines[1].strip()
    joined_sequence = ''.join(sequence.strip().split('...'))

    bps = {}
    bp_cnt = 0
    stks = {}
    stk_cnt = 0

    reading_bp = True
    for line in lines[3:]:
        line = line.strip()
        pieces = line.split(',')

        if line == '#info=stacking':
            reading_bp = False
            continue

        s, e = pieces[0].strip().split('-')
        s = int(s)
        e = int(e)
        ntd_pair = joined_sequence[s] + joined_sequence[e]
        rev_ntd_pair = joined_sequence[e] + joined_sequence[s]

        if reading_bp == True:
            if s not in bps:
                bps[s] = {}
            if e not in bps[s]:
                bps[s][e] = []
            interaction = get_three_letter_string_for_bp(pieces[1].strip(), pieces[2].strip())
            bps[s][e].append((s, e, ntd_pair, interaction))
            if e not in bps:
                bps[e] = {}
            if s not in bps[e]:
                bps[e][s] = []
            # rev_ntd_pair = ntd_pair[1] + ntd_pair[0]
            rev_interaction = get_reversed_interaction(interaction, 'bp')
            bps[e][s].append((e, s, rev_ntd_pair, rev_interaction))
            bp_cnt += 1
        else:
            if s not in stks:
                stks[s] = {}
            if e not in stks[s]:
                stks[s][e] = []
            interaction = pieces[1].strip()
            stks[s][e].append((s, e, ntd_pair, interaction))
            if e not in stks:
                stks[e] = {}
            if s not in stks[e]:
                stks[e][s] = []
            rev_interaction = get_reversed_interaction(interaction, 'stack')
            stks[e][s].append((e, s, rev_ntd_pair, rev_interaction))
            stk_cnt += 1

    return joined_sequence, bps, bp_cnt, stks, stk_cnt, joined_sequence

def get_one_hot_encoded_nucl(nucl):
    encoded_data = []
    nucl_list = ['A', 'C', 'G', 'U']
    for item in nucl_list:
        if item == nucl:
            encoded_data.append(1)
        else:
            encoded_data.append(0)

    return encoded_data

def get_encoded_interaction(interaction):
    interaction_list = ['cWW', 'cWH', 'cHW', 'cWS', 'cSW', 'cHH', 'cHS', 'cSH', 'cSS', 'tWW', 'tWH', 'tHW', 'tWS', 'tSW', 'tHH', 'tHS', 'tSH', 'tSS', 'upward', 'downward', 'inward', 'outward']
    if interaction in interaction_list:
        return interaction_list.index(interaction)

def get_one_hot_encoded_interaction(interaction):
    # print('interaction')
    # print(interaction)
    interaction_list = ['cWW', 'cWH', 'cHW', 'cWS', 'cSW', 'cHH', 'cHS', 'cSH', 'cSS', 'tWW', 'tWH', 'tHW', 'tWS', 'tSW', 'tHH', 'tHS', 'tSH', 'tSS', 'upward', 'downward', 'inward', 'outward']
    
    encoded_data = []
    
    for i in range(len(interaction_list)):
        encoded_data.append(0)

    if interaction in interaction_list:
        encoded_data[interaction_list.index(interaction)] = 1

    return encoded_data

def get_one_hot_encoded_bp(interaction):
    interaction_list = ['cWW', 'cWH', 'cHW', 'cWS', 'cSW', 'cHH', 'cHS', 'cSH', 'cSS', 'tWW', 'tWH', 'tHW', 'tWS', 'tSW', 'tHH', 'tHS', 'tSH', 'tSS']
    
    encoded_data = []
    
    for i in range(len(interaction_list)):
        encoded_data.append(0)

    if interaction in interaction_list:
        encoded_data[interaction_list.index(interaction)] = 1

    return encoded_data

def get_one_hot_encoded_stk(interaction):
    # print('interaction')
    # print(interaction)
    interaction_list = ['upward', 'downward', 'inward', 'outward']
    
    encoded_data = []
    
    for i in range(len(interaction_list)):
        encoded_data.append(0)

    if interaction in interaction_list:
        encoded_data[interaction_list.index(interaction)] = 1

    return encoded_data

def load_pdb_res_map(chain):
    """load sequence index->pdb index"""
    """{ref_index: (chain_id, pdb_index)}"""
    ret = {}
    # map_dir = '../nrPDBs_Old' # the directory for the mapping data
    fp = open(os.path.join(pdb_fasta_mapping_dir, get_modified_chain_id_if_any_lowercase_letter(chain)+'.rmsx.nch'))
    for line in fp.readlines():
        decom = line.strip().split('\t')
        ##################### for PDB #####################
        # if decom[0][0] == "'":
        #     ret[int(decom[1])] = (decom[0][1], decom[0][3:].replace('.', ''))
        # else:
        #     ret[int(decom[1])] = (decom[0][0], decom[0][1:].replace('.', ''))
        ##################### for PDB #####################
        ##################### for PDBx ####################
        if decom[0][0] == "'":
            chain_id = decom[0][1:].strip().split("'")[0]
            i = len(chain_id)+2
        else:
            chain_id = re.split('-?(\d+)',decom[0])[0]
            i = len(chain_id)

        if decom[0][-1].isalpha():
            icode = decom[0][-1]
            j = len(decom[0])-2
        else:
            icode = ''
            j = len(decom[0])

        seqnum = decom[0][i:j]
        ret[int(decom[1])] = (chain_id, seqnum, icode)
        ##################### for PDBx ####################
    return ret

def pdb_pos_map(pdb_res_map, m):
    """position in pdb index alignment"""
    ret = []
    for i in m:
        if i in pdb_res_map:
            ret.append(pdb_res_map[i])
        # if 
        else:
            # ret.append('na')
            ret.append(('', '', ''))
            logger.warning('!!!!!!!!!!!!!!!!!!!!!ALERT: APPENDING EMPTY TUPLE (NA) !!!!!!!!!!!!!!!!!!!!')

    return ret

def centroid(coord_list):
    if len(coord_list) > 0:
        return list(map(lambda z: 1.*z/len(coord_list), reduce(lambda x, y: (x[0]+y[0], x[1]+y[1], x[2]+y[2]), coord_list)))
    return None


# def get_atom_coordinate(pdb_fn, residue_list):

#     backbone_atoms, sugar_atoms = get_backbone_and_sugar_atoms()
#     pdb_id = os.path.basename(pdb_fn)[:4]

#     parser = FastMMCIFParser()
#     structure = parser.get_structure('struct', pdb_fn)

#     backbone = {}
#     sugar = {}

#     for chain_id, index, icd in residue_list:
#         # if chain_id == 'n' and index == 'a':
#         if chain_id == '':
#             continue
#         chain = structure[0][chain_id]
#         residues = chain.get_residues()
#         
#         my_residues = {}
#         for r in residues:
#             hetflag, resseq, icode = r.get_id()
#             my_residues[(resseq, icode)] = r
#             
#         i = int(index)
#         icode = icd if len(icd) > 0 else ' '

#         if (i, icode) not in my_residues:
#             # ret.append(0)
#             backbone[(pdb_id, chain_id, i, icd)] = [0., 0., 0.]
#             sugar[(pdb_id, chain_id, i, icd)] = [0., 0., 0.]
#         else:
#             atom_coord = []
#             for atom in backbone_atoms:
#                 if atom in my_residues[(i, icode)]:
#                     atom_coord.append(my_residues[(i, icode)][atom].get_vector())

#             backbone[(pdb_id, chain_id, i, icd)] = centroid(atom_coord)

#             atom_coord = []
#             for atom in sugar_atoms:
#                 if atom in my_residues[(i, icode)]:
#                     atom_coord.append(my_residues[(i, icode)][atom].get_vector())

#             sugar[(pdb_id, chain_id, i, icd)] = centroid(atom_coord)

#     return backbone, sugar, structure




def get_atom_coordinate(pdb_fn, residue_list, loop):

    backbone_atoms, sugar_atoms = get_backbone_and_sugar_atoms()
    pdb_id = os.path.basename(pdb_fn)[:4]
    backbone = {}
    sugar = {}
    MISSING_RESIDUE_COORD_FLAG = False 
    KEYERROR_FLAG = False

    # Nabila debug
    try:
        parser = FastMMCIFParser()
        structure = parser.get_structure('struct', pdb_fn)
    except KeyError as e:
         return [], [], [], MISSING_RESIDUE_COORD_FLAG, True


    for chain_id, index, icd in residue_list:

        if chain_id == '':
            continue

        chain = structure[0][chain_id]
        cur_residue = chain.get_residues()
        
        residue = list(cur_residue)
        residues = chain.get_residues()
        my_residues = {}

        for r in residues:
            
            hetflag, resseq, icode = r.get_id()
            my_residues[(resseq, icode)] = r
            
        i = int(index)
        icode = icd if len(icd) > 0 else ' '

        if (i, icode) not in my_residues:
            backbone[(pdb_id, chain_id, i, icd)] = [0., 0., 0.]
            sugar[(pdb_id, chain_id, i, icd)] = [0., 0., 0.]
            MISSING_RESIDUE_COORD_FLAG = True
        else:
            atom_coord = []
            for atom in backbone_atoms:
                if atom in my_residues[(i, icode)]:

                    # Nabila debug
                    if my_residues[(i, icode)][atom].get_vector() != None:
                        atom_coord.append(my_residues[(i, icode)][atom].get_vector())
            
            # Nabila debug
            if len(atom_coord) == 0:
                MISSING_RESIDUE_COORD_FLAG = True

            backbone[(pdb_id, chain_id, i, icd)] = centroid(atom_coord)

            atom_coord = []
            for atom in sugar_atoms:
                if atom in my_residues[(i, icode)]:
                    atom_coord.append(my_residues[(i, icode)][atom].get_vector())

            sugar[(pdb_id, chain_id, i, icd)] = centroid(atom_coord)

    # Nabila debug
    return backbone, sugar, structure, MISSING_RESIDUE_COORD_FLAG, KEYERROR_FLAG


def get_pdb_index_list(lp):
    pdb_chain, regions = lp.split(':')
    # segments = regions.strip().split('_')
    # index_list = []
    r = list(map(lambda x: x.split('-'), regions.split('_')))
    index_list = reduce(lambda y, z: y+z, list(map(lambda x: list(range(int(x[0]), int(x[1])+1)), r)))
    pdb_res_map = load_pdb_res_map(pdb_chain)
    pdb_index_list = pdb_pos_map(pdb_res_map, index_list)

    return pdb_index_list


def generate_graphs_for_loops(user_input_fname, families, partial_pdbx_dir, output_dir, use_loop_name_in_graph_fname):

    loop_dic = {}
    FILTERED_LOOP_COUNT = 0

    # Nabila debug
    fout = open("Missing_coordinate_filtered_loops.txt", "w")
    fout.close()

    fout2 = open("No_bp_interaction_filtered_loops.txt", "w")
    fout2.close()

    fout3 = open("Short_loops.txt", "w")
    fout3.close()

    for encoded_fam_id, family_id in enumerate(families):
     
        loops = families[family_id]
       
        for loop in loops:
            
            loop = str(strToNode(loop))
            index_dict = {}
            pdb_pm = get_pdb_index_list(loop)

            if len(pdb_pm) < 3:
                logger.warning("Less than 3 nucleotides in loop " + convert_a_loop_from_FASTA_to_PDB(loop) + ". Skipping loop.")
                FILTERED_LOOP_COUNT += 1
                fout3 = open("Short_loops.txt", "a")
                fout3.write(convert_a_loop_from_FASTA_to_PDB(loop) + ",")
                fout3.close()
                continue                

            ### Generate coordinates for nodes
            # Nabila debug
            coord_backbone, coord_sugar, pdb_structure, MISSING_RESIDUE_COORD_FLAG, KEYERROR_FLAG = get_atom_coordinate(os.path.join(partial_pdbx_dir, loop.replace(':', '_') + '.cif'), pdb_pm, loop)
            if KEYERROR_FLAG:
                logger.warning("KeyError encountered in loop " + convert_a_loop_from_FASTA_to_PDB(loop) + ". Skipping loop.")
                FILTERED_LOOP_COUNT += 1
                fout = open("Missing_coordinate_filtered_loops.txt", "a")
                fout.write(convert_a_loop_from_FASTA_to_PDB(loop) + ",")
                fout.close()
                continue

            # Nabila debug
            if MISSING_RESIDUE_COORD_FLAG:
                logger.warning("Missing nucletide backbone coordinates in loop " + convert_a_loop_from_FASTA_to_PDB(loop) + ". Skipping loop.")
                FILTERED_LOOP_COUNT += 1
                fout = open("Missing_coordinate_filtered_loops.txt", "a")
                fout.write(convert_a_loop_from_FASTA_to_PDB(loop) + ",")
                fout.close()                
                continue

            ### Generate Edge directions (difference of coordinates between the connecting nodes)
            coord_backbone_keys = coord_backbone.keys()
            edge_direction = []

            for ind1 in coord_backbone_keys:
                id1_edge_direction = []
                for ind2 in coord_backbone_keys:
                    cur_edge_direction = [coord_backbone[ind1][0]-coord_backbone[ind2][0], coord_backbone[ind1][1]-coord_backbone[ind2][1], coord_backbone[ind1][2]-coord_backbone[ind2][2]]
                    id1_edge_direction.append(cur_edge_direction)
                edge_direction.append(id1_edge_direction)


            ### Generate RMSD Adj Matrix
            for ind in sorted(coord_backbone):
                simplified_index, index_dict = get_simplified_index(index_dict, ind)

            adj_matrix = []
            for i in range(len(index_dict)):
                temp_list = []
                for j in range(len(index_dict)):
                    temp_list.append(0.0)
                adj_matrix.append(temp_list)

            for ind1 in sorted(coord_backbone):
                for ind2 in sorted(coord_backbone):
                    dist = distance_3d(coord_backbone[ind1][0], coord_backbone[ind1][1], coord_backbone[ind1][2], coord_backbone[ind2][0], coord_backbone[ind2][1], coord_backbone[ind2][2])
                    adj_matrix[index_dict[ind1]][index_dict[ind2]] = dist
            adj_matrix = np.array(adj_matrix)

            loop_fn = os.path.join(loop_dir, loop.replace(':', '_') + '.smf')
            if not os.path.exists(loop_fn):
                missing_loop_fn = os.path.join(loop_dir, 'missing_res', get_loop_type(loop), loop.replace(':', '_') + '.smf')
                if os.path.exists(missing_loop_fn):
                    ger.warning('Loop contains significant amount of missing residues. Skipping loop: ' + str(loop))
                else:
                    logger.error('Loop file not found. Skipping loop: ' + str(loop))
                cologntinue

            joined_sequence, bps, bp_cnt, stks, stk_cnt, joined_sequence = load_loop_data(loop)

            if bp_cnt == 0:
                # logger.warning("No base-pair interactions exist in loop " + convert_a_loop_from_FASTA_to_PDB(loop) + ". Skipping loop.")
                FILTERED_LOOP_COUNT += 1
                fout2 = open("No_bp_interaction_filtered_loops.txt", "a")
                fout2.write(convert_a_loop_from_FASTA_to_PDB(loop) + ",")
                fout2.close()                
                continue


            nucl_list = ['A', 'C', 'G', 'U']
            if any([nucl not in nucl_list for nucl in joined_sequence]):
                logger.warning("Missing nucletide type (A, C, G, U) in loop " + convert_a_loop_from_FASTA_to_PDB(loop) + ". Loop sequence " + joined_sequence + ". Skipping loop.")
                FILTERED_LOOP_COUNT += 1
                fout = open("Missing_coordinate_filtered_loops.txt", "a")
                fout.write(convert_a_loop_from_FASTA_to_PDB(loop) + ",")
                fout.close()
                continue
           
            node_features = []
            for nucl in joined_sequence:
                node_features.append(get_one_hot_encoded_nucl(nucl))

            node_features = np.array(node_features)


            ### Base-pair edge features
            bp_interaction_dict = {}
            bp_edges = []

            ### Handling IL, HL, ML ###
            pdb_chain, regions = loop.strip().split(':')
            regions = regions.strip().split('_')

            reg_start_list_dic = {}
            sorted_regions = []
            
            for reg_ind in range(len(regions)):
                region = regions[reg_ind].split("-")
                start, end = int(region[0]), int(region[1])
                reg_start_list_dic[start] = reg_ind

            sorted_start_list = sorted(reg_start_list_dic.keys())

            for start_key in sorted_start_list:
                key_index = reg_start_list_dic[start_key]
                sorted_regions.append(regions[key_index])

            region1_start = int(sorted_regions[0].split("-")[0])
            region_end = 0

            for index, item in enumerate(sorted_regions):
                region = item.split("-")
                start, end = int(region[0]), int(region[1])

                if index == 0:
                    loop_n1 = start - region1_start
                    loop_n2 = end - region1_start
                    region_end = loop_n2
                else:
                    loop_n1 = region_end + 1
                    loop_n2 = loop_n1 + end - start
                    region_end = loop_n2                   

                ### Adding phosphodiester bond
                for i in range(loop_n1, loop_n2):
                    bp_interaction_dict[(i, i+1)] = np.array([1, 0])
                    bp_edges.append((i, i+1))
                    bp_interaction_dict[(i+1, i)] = np.array([0, 1])
                    bp_edges.append((i+1, i))
            ### Handling IL, HL, ML ###            

            # loop_index = loop.split(":")[1]
            # loop_index = loop_index.split("_")
            # loop_start_index, loop_end_index = loop_index[0], loop_index[1]
            
            # loop_start_index = loop_start_index.split("-")
            # loop_start_ind1, loop_start_ind2 = int(loop_start_index[0]), int(loop_start_index[1])

            # loop_end_index = loop_end_index.split("-")
            # loop_end_ind1, loop_end_ind2 = int(loop_end_index[0]), int(loop_end_index[1])

            # if loop_start_ind1 < loop_end_ind1:
            #     loop_start_n1, loop_start_n2, loop_end_n1, loop_end_n2 = loop_start_ind1 - loop_start_ind1, loop_start_ind2 - loop_start_ind1, loop_start_ind2 - loop_start_ind1 + 1, loop_start_ind2 - loop_start_ind1 + 1 + loop_end_ind2 - loop_end_ind1
            # else: 
            #     loop_start_n1, loop_start_n2, loop_end_n1, loop_end_n2 = loop_end_ind1 - loop_end_ind1, loop_end_ind2 - loop_end_ind1, loop_end_ind2 - loop_end_ind1 + 1, loop_end_ind2 - loop_end_ind1 + 1 + loop_start_ind2 - loop_start_ind1

            # ### Adding phosphodiester bond
            # for i in range(loop_start_n1, loop_start_n2):
            #     bp_interaction_dict[(i, i+1)] = np.array([1, 0])
            #     bp_edges.append((i, i+1))
            #     bp_interaction_dict[(i+1, i)] = np.array([0, 1])
            #     bp_edges.append((i+1, i))

            # for i in range(loop_end_n1, loop_end_n2):
            #     bp_interaction_dict[(i, i+1)] = np.array([1, 0])
            #     bp_edges.append((i, i+1))
            #     bp_interaction_dict[(i+1, i)] = np.array([0, 1])
            #     bp_edges.append((i+1, i))

            ### Adding base-pairs
            for ind1 in bps:
                for ind2 in bps[ind1]:
                    for item in bps[ind1][ind2]:
                        i, j, nucl_pair, interaction = item

                        if (i, j) not in bp_interaction_dict:
                            bp_interaction_dict[(i, j)] = np.array([0, 0])
                        bp_interaction_dict[(i, j)] = np.append(bp_interaction_dict[(i, j)], get_one_hot_encoded_bp(interaction))
                        if (i, j) not in bp_edges:
                            bp_edges.append((i, j))

            for (i, j) in bp_interaction_dict:
                if len(bp_interaction_dict[(i, j)]) < 3:
                    bp_interaction_dict[(i, j)] = np.append(bp_interaction_dict[(i, j)], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                       
            bp_edge_features = []
            for (i, j) in bp_interaction_dict:
                bp_edge_features.append(bp_interaction_dict[(i, j)])

            bp_edge_features = np.array(bp_edge_features)

    
            ### Orientation edge features
            stk_interaction_dict = {}
            stk_edges = []

            for ind1 in stks:
                for ind2 in stks[ind1]:
                    for item in stks[ind1][ind2]:
                        i, j, nucl_pair, interaction = item
                        stk_interaction_dict[(i, j)] = np.array(get_one_hot_encoded_stk(interaction))
                        stk_edges.append((i, j))

            stk_edge_features = []
            for (i, j) in stk_interaction_dict:
                stk_edge_features.append(stk_interaction_dict[(i, j)])
 
            stk_edge_features = np.array(stk_edge_features)

            loop_dic[loop] = [family_id, node_features, adj_matrix, bp_edges, bp_edge_features, stk_edges, stk_edge_features, coord_backbone, edge_direction, joined_sequence]
            
    motif_family_list = output_to_file_v2(user_input_fname, output_dir, use_loop_name_in_graph_fname, loop_dic)

    print("")
    print("Number of filtered loops: ", FILTERED_LOOP_COUNT)
    return motif_family_list


def get_fam_id(loop, families):
    # default_val = get_loop_type(loop)
    for fam_id in families:
        if loop in families[fam_id]:
            if fam_id.lower() in known_motif_shortcode:
                return known_motif_shortcode[fam_id.lower()]
            # if fam_id.lower() in provided_family_info:
            #     return provided_family_info[fam_id.lower()]
            return fam_id
    # return default_val

def output_to_file_v2(user_input_fname, graph_dir, use_loop_name_in_graph_fname, loop_dic):

    input_fname = os.path.join(data_dir, user_input_fname)
    f = open(input_fname + ".pickle", 'rb')
    known_families = pickle.load(f)
    f.close()

    create_directory(graph_dir)

    graph_id = 0
    prev_fam_id = ''
    motif_family_list = []

    for loop in loop_dic:
   
        fam_id, node_features, adj_matrix, bp_edges, bp_edge_features, stk_edges, stk_edge_features, coord_backbone, edge_direction, joined_sequence = loop_dic[loop][0], loop_dic[loop][1], loop_dic[loop][2], loop_dic[loop][3], loop_dic[loop][4], loop_dic[loop][5], loop_dic[loop][6], loop_dic[loop][7], loop_dic[loop][8], loop_dic[loop][9]
        known_fam_id = get_fam_id(loop, known_families)

        if known_fam_id not in motif_family_list:
            motif_family_list.append(known_fam_id)

        if fam_id == prev_fam_id:
            graph_id += 1
        else:
            prev_fam_id = fam_id
            graph_id = 0

        graph_fname = known_fam_id + '_Graph_' + str(graph_id) + '.g'
        if use_loop_name_in_graph_fname:
            graph_fname = known_fam_id + '_' + loop.replace(':', '_') + '.g'

        fp = open(os.path.join(graph_dir, graph_fname), 'w')
        fp.write('#Motif location:\n' + convert_a_loop_from_FASTA_to_PDB(loop) + '\t(PDB)\n' + loop + '\t(FASTA)\n')
        fp.write('#Motif sequence:\n' + joined_sequence + '\n\n')
        
        # if input_index_type == 'pdb':
        #     fp.write('(PDB)')
        # else:
        #     fp.write('(FASTA)')
        # fp.write('\n\n')

        fp.write('#Number_of_Nodes:\n')
        fp.write(str(len(node_features)) + '\n')

        fp.write('#Node_Features:\n')
        for row in range(len(node_features)):
            for col in range(len(node_features[row])):
                fp.write(str(node_features[row][col]) + '\t')
            fp.write('\n')

        fp.write('#Node_Coordinates:\n')
        for res in coord_backbone:
            for coor in range(len(coord_backbone[res])):
                fp.write(str(round(coord_backbone[res][coor], 2)) + '\t')
            fp.write('\n')

        fp.write('#Adjacency_Matrix:\n')
        for row in range(len(adj_matrix)):
            for col in range(len(adj_matrix[row])):
                fp.write(str(round(adj_matrix[row][col], 2)) + '\t')
            fp.write('\n')

        fp.write('#Edge_Orientations:\n')
        for ind1 in range(len(edge_direction)):
            for ind2 in range(len(edge_direction)):
                for coor in range(len(edge_direction[ind1][ind2])):
                    fp.write(str(round(edge_direction[ind1][ind2][coor], 2)))
                    if coor != 2:
                        fp.write(',')
                fp.write('\t')
            fp.write('\n')              

        fp.write('#Bond_Edges:\n')
        fp.write(str(bp_edges))
        fp.write('\n')

        fp.write('#Bond_Edge_Features:\n')
        for row in range(len(bp_edge_features)):
            for col in range(len(bp_edge_features[row])):
                fp.write(str(bp_edge_features[row][col]) + '\t')
            # fp.write(str(graph.e[j]) + '\n')
            fp.write('\n')

        fp.write('#Orientation_Edges:\n')
        fp.write(str(stk_edges))
        fp.write('\n')

        fp.write('#Orientation_Edge_Features:\n')
        for row in range(len(stk_edge_features)):
            for col in range(len(stk_edge_features[row])):
                fp.write(str(stk_edge_features[row][col]) + '\t')
            fp.write('\n')

        fp.write('#Graph_label:\n')
        fp.write(known_fam_id + '\n')
        fp.close()

    return motif_family_list


if __name__ == '__main__':
    main()
