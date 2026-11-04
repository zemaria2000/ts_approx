from scipy.optimize import minimize
import numpy as np

class PolyCreator:
    
    """
        Class that will create a polynomial spline of a specific degree, given a previous fit polynomial, with two main constraints:
            - continuity (function value at the end of the given spline must equal the value of the new spline at the start of the segment)
            - differentiability (the derivate at the split point must be the same for both splines)
    """

    def __init__(self,
                 original_spline,
                 target_idxs: tuple,
                 prev_start_idx: int,
                 y_real: np.ndarray,
                 t_step: float = 1.0,
                 ):
        """
            Args:
                - original_spline: the spline that was fitted to the previous segment, which will be used as a constraint for the new spline
                - target_idxs: the indexes of the time segment that we want to fit the new spline to
                - prev_start_idx: the start index of the previous segment, which will be used to calculate the derivative for the differentiability constraint
                - y_real: the real values of the time series in the target segment, which will be used to evaluate the performance of the new spline
                - t_step: the step size for the time variable, which will be used to create the time array for the optimization process
        """
        self.original_spline = original_spline
        self.start_idx, self.end_idx = target_idxs
        self.prev_start_idx = prev_start_idx
        if y_real.ndim == 1:
            y_real = y_real[None, :]
        self.y_real = y_real
        self.t_step = t_step
        n_points = self.y_real.shape[1]
        self.u = np.arange(n_points, dtype=float) * self.t_step
        self.t = self.start_idx + self.u
        # Auxiliary flag to indicate whether we are working at the initial segment
        self.is_initial_segment = 1 if self.original_spline is None else 0
        # Defining the constraints for the optimisation process
        self._define_constraints()

        np.random.seed(42)

    
    #######################################################################
    ######################### AUXILIARY FUNCTIONS #########################
    #######################################################################

    def _define_constraints(self):
        """
            Auxiliary function that will automatically define the continuity and differentiability constraints for the optimisation process
        """
        # NOTE: If we are working with the initial segment, there is no previous spline to be used as a constraint. In this case, we will not define any constraints for the optimisation process
        if self.is_initial_segment:
            self.f1_t = None
            self.f1_linha_t = None
        else:
            # 1. Continuity
            self.f1_t = self.original_spline(int(self.start_idx - self.prev_start_idx))
            # 2. Differentiability
            # self.f1_linha_t = self.original_spline(int(self.start_idx - self.prev_start_idx)) - self.original_spline(int(self.start_idx - self.prev_start_idx - self.t_step))
            self.f1_linha_t = np.polyder(self.original_spline)(self.start_idx - self.prev_start_idx)


    #######################################################################
    #######################################################################
    #######################################################################


    def cost_function(self, 
                      x: np.ndarray):
        """
            Const function based on the MSE between the real values of the time series in the target segment(s) and the values predicted by the new spline, given a set of coefficients.
            Args:
                - x: the array of decision variables for the optimisation problem
        """
        # Create an auxiliary matrix for the function variables per sample, that is, with shape (n_samples, n_coeffs)
        y_pred = np.zeros(shape = (len(self.t), len(x) + 2))
        
        if self.is_initial_segment:
            # Higher degree terms - defined by the decision variables
            for i in range(0, len(x)):
                y_pred[:, i] = x[i]*(self.u)**i
        else:
            # Degree 0 term - equal to f1_t
            y_pred[:, 0] = self.f1_t
            # Degree 1 term - equal to f1_linha_t * (t - t0)
            y_pred[:, 1] = self.f1_linha_t * self.u
            # Higher degree terms - defined by the decision variables
            for i in range(2, len(x) + 2):
                y_pred[:, i] = x[i-2]*(self.u)**i

        # Predictions are the sum of all terms, per row
        y_pred = np.sum(y_pred, axis = 1)

        residuals = self.y_real - y_pred[None, :]
        return np.mean((residuals)**2)
        # # SSE between our spline predictions and all real values
        # return np.sum((self.y_real - y_pred[None, :])**2)
    
    # def optimize(self,
    #                   poly_degree: int = 3,
    #                   x0: np.ndarray = None,
    #                   method: str = 'nelder-mead',
    #                   options: dict = {'xatol': 1e-8, 'disp': True}):
    #     """
    #         Function that runs the optimisation process to find the optimal coefficients for the new spline, given an initial guess and the cost function defined above.
    #         Args:
    #             - poly_degree: the degree of the polynomial spline to be fitted
    #             - x0: if we want to provide an initial solution to the optimisation process
    #             - method: the optimisation method to be used, as defined in scipy.optimize.minimize
    #             - options: the options for the optimisation process, as defined in scipy.optimize.minimize
    #     """
    #     # Create an initial guess, if not provided
    #     if x0 is None:
    #         # NOTE: this will depend on whether we have (or not) constraints at the beginning of the spline. When no constraints, we need to create all coefficients!
    #         if self.is_initial_segment:
    #             x0 = np.random.rand(poly_degree + 1)
    #         else:
    #             x0 = np.random.rand(poly_degree - 1) # Degree 0 and 1 are automatically defined by the constraints
        
    #     # Run the optimisation process
    #     self.opt_res = minimize(fun = self.cost_function,
    #                             x0 = x0,
    #                             method = method,
    #                             options = options)
        
    #     # Create a polynomial function based on the optimal coefficients found
    #     if self.is_initial_segment:
    #         self.opt_coeffs = self.opt_res.x
    #     else:
    #         self.opt_coeffs = np.concatenate((np.array([self.f1_t, self.f1_linha_t]), self.opt_res.x))
    #     self.opt_coeffs = self.opt_coeffs[::-1]  # Reverse the order of coefficients to match the expected input for the polynomial function

    #     return self.opt_coeffs


    def optimize(self, poly_degree: int = 3, options: dict = {'xatol': 1e-8, 'disp': True}):
        """
        Fit a polynomial spline using linear least squares,
        preserving the existing C0/C1 constraints.
        """
        if poly_degree < 0:
            raise ValueError("Polynomial degree must be nonnegative.")

        if not self.is_initial_segment and poly_degree < 1:
            raise ValueError("C0/C1 parameterisation requires degree >= 1.")

        # Average target across all time series
        y_target = np.mean(self.y_real, axis = 0)

        if self.is_initial_segment:
            # All polynomial coefficients are unknown
            A = np.vander(self.u, N = poly_degree + 1, increasing = True)
            b = y_target

            coeffs, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

        else:
            # Degree 0 and 1 coefficients are fixed by continuity
            fixed_terms = self.f1_t + self.f1_linha_t * self.u
            b = y_target - fixed_terms

            if poly_degree == 1:
                coeffs = np.array([])
                residuals = np.array([])
                rank = 0
                s = np.array([])
            else:
                A = np.column_stack([
                    self.u**i for i in range(2, poly_degree + 1)
                ])
                coeffs, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

            coeffs = np.concatenate(([self.f1_t, self.f1_linha_t], coeffs))

        # Reverse coefficients for np.poly1d
        self.opt_coeffs = coeffs[::-1]

        return self.opt_coeffs
