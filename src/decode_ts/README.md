* ```ess_sampler.py```: set of functions to conduct expanded dataset generation
* ```explanation_module.py```: series of methods that allow to deploy the entire framework, from (1) identifying boundary samples through KNN, (2) generating the discrete grids, (3) selecting the top N paths, (4) generating the groups of prototypes
* ```metrics.py```: metrics utils
* ```nn.py```: functions to build different autoencoders (only sparse_ae being currently used)
* ```plotting.py```: class for plotting purposes (color palette consistency, fonts, etc)
* ```preprocessing.py```: methods to conduct an equal preprocessing procedure to all datasets
* ```tree_approx.py```: main class to generate the splines from entire datasets
* ```utils.py```: general utils for the entire repository
* ```opt```: folder with optimisation classes:
    * ```ae.py```: optimisation class for the sparse AE
    * ```exp_module.py```: optimisation class for the overall decode-ts framework
    * ```poly_opt.py```: auxiliary optimisation class for the splines, focused on the polynomials
    * ```spline_opt.py```: main spline optimisation class