import torch
from scipy.stats import norm as scipy_norm
import numpy as np
import PA_as_BT.utils as utils

S = torch.distributions.normal.Normal(0, 1)
Device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class fdp:
    def __init__(self):
        pass

    @property
    def name(self):
        return self._name()
    
    
    def trade_off_function(self):
        '''assert all value in tensor FP is in [0, 1]'''
        raise NotImplementedError
    
    def fix_point(self):
        '''return the point where self.trade_off_function(x) = x'''
        points = int(1e6)
        x = torch.linspace(0, 0.5, points)
        y = self.trade_off_function(x)
        dif = torch.abs(x - y)

        '''find the point where the difference is minimized'''
        idx = torch.argmin(dif)
        return float(x[idx]), float(y[idx])

    def eps_from_delta(self):
        '''return eps, delta, dp'''
        raise NotImplementedError
    
    def mi_upper_bound(self, p, fdp_parameter):

        '''return the upper bound of mutual information'''
        if fdp_parameter is not None:
            self.set_fdp_parameter(fdp_parameter)

        if not isinstance(p, torch.Tensor):
            p = torch.tensor(p)

        points = int(1e4)
        x = torch.linspace(1e-7, 1 - 1e-7, points, device=Device)

        h = utils.binary_entropy
        def F(x, p):
            f_x = self.trade_off_function(x)
            # print(f'f_x: {f_x}')
            return h(p * f_x + (1 - p) * (1- x)) - p * h(f_x) - (1 - p) * h(1 - x)
        # data = F(x, f_dp, p)

    
        # return torch.max(F(x, f_dp, p))
        data = F(x, p)
        
        '''return the index the max of data'''
        max_index = torch.argmax(data)
        ub_by_force = data[max_index]
        x_max = x[max_index]
        return ub_by_force

    def fdp_from_mi_upper_bound(self, p, mi_upper_bound):
        '''return the fdp that has the same upper bound'''
        assert 0 <= p <= 1
        assert 0 <= mi_upper_bound <= 1
        return self.parameterized_fdp_from_mi_upper_bound(p, mi_upper_bound)

    
class eps_delta_dp(fdp):
    def __init__(self, eps, delta):
        self.eps = torch.tensor(eps)
        self.delta = torch.tensor(delta)
        # self.name = 'eps_delta_DP'

    def _name(self):
        return f' eps_delta_DP with $({self.eps}, {self.delta})$'
    
    def set_fdp_parameter(self, fdp_parameter):
        self.eps, self.delta = fdp_parameter

    def trade_off_function(self, FP):
        assert (FP >= 0).all() and (FP <= 1).all()
        def eps_delta_u(x, eps, delta):
            return 1 - delta - torch.exp(eps)* x
        def eps_delta_l(x, eps, delta):
            return (1 - delta - x) * np.exp(-eps)
        def eps_delta(x, eps, delta):
            zeros = torch.zeros_like(x)
            max1 = torch.maximum(eps_delta_u(x, eps, delta), zeros)
            max2 = torch.maximum(eps_delta_l(x, eps, delta), max1)
            return max2
        
        if not isinstance(self.eps, torch.Tensor):
            self.eps = torch.tensor(self.eps)
        if not isinstance(self.delta, torch.Tensor):
            self.delta = torch.tensor(self.delta)
        return eps_delta(FP, self.eps, self.delta)+ + 1e-9
    
    def eps_from_delta(self, delta):
        '''return eps given delta'''
        if delta < self.delta:
            return np.inf
        else:
            eps = torch.log( 
                (1 - delta) / (1 - self.delta) * (1 + torch.exp(torch.tensor(self.eps))) - 1 
                ) 
            return float(eps)
    
    def parameterized_fdp_from_mi_upper_bound(self, *, p, mi_upper_bound):
        left_eps = 0
        right_eps = 10
        while right_eps - left_eps > 1e-3:
            eps = (left_eps + right_eps) / 2
            if self.mi_upper_bound(p, fdp_parameter = (eps, self.delta)) <= mi_upper_bound: #mu too samll
                left_eps = eps
            else:  #mu too big
                right_eps = eps
        # return (eps, self.delta), self.name
        return {'parameter': (eps, self.delta), 'info': self.name}

class GDP(fdp):
    def __init__(self, sensitivity, std):
        self.mu = sensitivity / std
        # self.name = 'GDP'

    '''give a name property'''
    def _name(self):
        return f' GDP with $\mu = {self.mu}$'
    
    def set_fdp_parameter(self, fdp_parameter):
        self.mu = fdp_parameter

    def trade_off_function(self, FP):
        cdf = S.cdf
        ppf = S.icdf
        return cdf( ppf(1 - FP) - self.mu ) + 1e-9
    
    def delta_from_eps(self, eps, mu):

        # raise NotImplementedError
        '''return delta given eps and mu'''

        log_cdf = scipy_norm.logcdf

        if isinstance(eps, torch.Tensor):
            eps_ = eps.cpu().numpy()
        else:
            eps_ = eps

        log_left = log_cdf(-eps_ / mu + mu / 2)
        log_right = log_cdf(-eps_ / mu - mu / 2) + eps_

        # print(f'eps: {eps}, log_left: {log_left}, log_right: {log_right}')
        computed_delta = np.exp(
            log_right + np.log(np.expm1(log_left - log_right))
        )
        return computed_delta
    
    def eps_from_delta(self, delta):
 
        '''fixing from mu = 1, std = std to std = 1, mu = 1/std'''
        mu = self.mu

        '''method 1'''
        eps_min, eps_max = -1e2, 1e2
        eps = torch.tensor((eps_min + eps_max) / 2)

        ite_num = 0 
        while True:
            # computed_delta = cdf(-eps / mu + mu / 2) - math.e**eps * cdf(-eps / mu - mu / 2)
            computed_delta = self.delta_from_eps(eps, mu)
            
            if computed_delta < delta:
                eps_max = eps
            else:
                eps_min = eps
            eps = (eps_min + eps_max) / 2

            ite_num += 1
            if ite_num > 20:
                break


        return float(eps)
    
    def parameterized_fdp_from_mi_upper_bound(self, *, p, mi_upper_bound):
        left_mu_gdp = 0
        right_mu_gdp = 20
        while right_mu_gdp - left_mu_gdp > 1e-3:
            mu_gdp = (left_mu_gdp + right_mu_gdp) / 2
            if self.mi_upper_bound(p, fdp_parameter = mu_gdp) <= mi_upper_bound: #mu too samll
                left_mu_gdp = mu_gdp
            else:  #mu too big
                right_mu_gdp = mu_gdp
        return {'parameter': mu_gdp, 'info': self.name}
        
    

class fdp_laplace(fdp):
    def __init__(self, mu_l):
        self.mu_l = mu_l
        # self.name = 'GDP'

    '''give a name property'''
    def _name(self):
        return f' fdp_laplace with $\mu_l = {self.mu_l}$'
    
    def set_fdp_parameter(self, fdp_parameter):
        self.mu_l = fdp_parameter

    def trade_off_function(self, FP):
        FN = torch.zeros_like(FP)
        loc_1 = FP < np.exp(-self.mu_l) / 2
        loc_3 = FP > 1 / 2
        loc_2 = ~loc_1 & ~loc_3

        FN[loc_1] = 1 - np.exp(self.mu_l) * FP[loc_1]
        FN[loc_2] = np.exp(-self.mu_l) / 4 / FP[loc_2]
        FN[loc_3] = np.exp(-self.mu_l) * (1 - FP[loc_3])
        # cdf = S.cdf
        # ppf = S.icdf
        return FN + 1e-9
    
    def delta_from_eps(self, eps, mu):
        '''return delta given eps and mu'''
        if eps >= self.mu_l:
            return 0
        else:
            assert eps >= 0
            tangle_point = ( np.exp(- self.mu_l - eps) / 4 ) ** 0.5
            y_point = np.exp(-self.mu_l) / 4 / tangle_point
            delta = 1 - y_point - tangle_point * np.exp(eps)
            assert delta >= 0
            return delta
    
    def eps_from_delta(self, delta):
        if delta == 0:
            return self.mu_l
        # raise NotImplementedError
        # s_time = time.time()
        '''fixing from mu = 1, std = std to std = 1, mu = 1/std'''
        mu_l= self.mu_l

        '''method 1'''
        eps_min, eps_max = -1e2, 1e2
        eps = torch.tensor((eps_min + eps_max) / 2)

        ite_num = 0 
        while True:
            computed_delta = self.delta_from_eps(eps, mu_l)
            
            if computed_delta < delta:
                eps_max = eps
            else:
                eps_min = eps
            eps = (eps_min + eps_max) / 2

            ite_num += 1
            if ite_num > 20:
                break

        return float(eps)
    
    def parameterized_fdp_from_mi_upper_bound(self, *, p, mi_upper_bound):
    
        left_mu_l = 0
        right_mu_l = 20
        while right_mu_l - left_mu_l > 1e-3:
            mu_l = (left_mu_l + right_mu_l) / 2
            if self.mi_upper_bound(p, fdp_parameter = mu_l) <= mi_upper_bound: #mu too samll
                left_mu_l = mu_l
            else:  #mu too big
                right_mu_l = mu_l
        return {'parameter': mu_l, 'info': self.name}
    

