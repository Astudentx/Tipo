import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    def __init__(self):

        self.y_path = os.path.join(BASE_DIR, 'data', 'pro_final.npy')
        self.noy_path = os.path.join(BASE_DIR, 'data', 'pa_final.npy')
         #self.nono_path = './data/data_0_540.npy'
        self.nono_path = os.path.join(BASE_DIR, 'data', 'no.npy')
        self.pa_pro_path = os.path.join(BASE_DIR, 'data', 'pa_pro.npy')


        #self.y_path = '../Download_iPo/pro_fill_embeddings.npy'
        #self.y_path = '../Download_iPo/pro_juhe_data.npy'
        #self.noy_path = '../Download_iPo/pa_fill_embeddings.npy'
        #self.noy_path = '../Download_iPo/pa_juhe_data.npy'
        # self.nono_path = './data/data_0_540.npy'
        #self.nono_path = '../Download_iPo/no_juhe_data.npy'
        #self.pa_pro_path = '../Download_iPo/dual_juhe_data.npy'        # self.patho_path = './data/Ptobiotics_238.npy'
        # self.nonpatho_path = './data/Non-probiotics_338.npy'

        self.nums_dic = {3: 32, 4: 136, 5: 512, 6: 2080, 7: 8192, 'all': 10952}
        self.freqs_nums = self.nums_dic['all']
        # self.freqs_nums = 680
        # self.nums_dics = {3: 32, 4: 168, 5: 680, 6: 2760, 7: 10952}

        # self.fibi_nums = self.nums_dics[4]
        self.demd_s = 2
        # self.k5_idx = [168, 680]
        # self.k6_idx = [680, 2760]
        # self.k7_idx = [2760, 10952]
        # for one freqs file
        self.all_freqs = ''
        self.all_labels = ''
        self.test_path = ''
        # set ResNet module
        # self.hidden_layers = [1024, 512, 256]
        self.hidden_layers = [512, 256, 128]
        # set DeepNet module
        self.deep_layers = [10952,4096, 2048, 1024, 512]
        #self.deep_layers = [10952, 4096, 2048, 1024, 512]
        # set CrossNet layers
        self.num_cross_layers = 7
        # self.k_fold = 10
        # self.end_dims = [2048, 1024, 512, 256]
        self.end_dims = [1024, 512, 256]
        self.out_layer_dims = 1024
        self.val_size = 0.5
        # remove half val data to test data
        self.test_size = 0.3
        self.random_state = 1
        self.num_epoch = 80
        self.patience = 30
        self.batch_size = 256
        self.Dropout = 0.3
        self.lr = 0.0001
        # self.lr = 0.01
        self.l2_regularization = 0.0001
        self.device_id = 0
        self.use_cuda = True
        # self.save_model = False
        self.save_model = True
        # self.model_name = 'models/k3-7_model.pt'
        self.output_base_path = os.path.join(BASE_DIR, 'result')
        self.best_model_name = 'best_model.pt'
        self.model_name = os.path.join(BASE_DIR, 'result', 'TiPo_fold_5_best_model.pt')
        # self.save_name = 'models/cross_model.pt'
        self.field = "field_all"
        # field_interaction/field_each/field_all
