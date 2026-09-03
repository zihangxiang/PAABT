import numpy as np
from scipy.stats import binom
import math

import sys
import os
import scipy    

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PA_as_BT import utils as fdp_utils
from PA_as_BT import fdp

'''p_mn_e <-> mi <-> fdp <-> eps dp'''

''''''
def v_hoeffding(n, gamma):
    return (1 / 2 / n * math.log(1 / (1 - gamma)))**0.5

def v_sophiscated(n, p_min_e, gamma):
    return p_min_e - binom.ppf(1 - gamma, n, p_min_e) / n

def find_p_min_e_with_confidence(*, p, n, gamma, e_bar):
    # return e_bar + v_hoeffding(n, gamma)

    p_min_e_small = 0.01
    p_min_e_large = 0.499

    while p_min_e_large - p_min_e_small > 1e-4:
        p_min_e = (p_min_e_small + p_min_e_large) / 2

        v = v_sophiscated(n, p_min_e, gamma)

        mi_ub_from_real_error = mi_ub_from_e_confi(e_bar + v, p)
        mi_ub_from_assumption = mi_ub_from_e_confi(p_min_e, p)

        if mi_ub_from_real_error <= mi_ub_from_assumption:
            p_min_e_small = p_min_e
        else:
            p_min_e_large = p_min_e
    return p_min_e

def eps_from_error(*, p, e_bar,n, gamma, delta, fdp):
    e_bar = min(e_bar, 1 - e_bar)
    p_min_e = find_p_min_e_with_confidence(
        p = p,
        n = n,
        gamma = gamma,
        e_bar = e_bar
    )
    print(f'found p_min_e: {p_min_e} at n: {n}, e_bar: {e_bar}, p: {p}, gamma: {gamma}')
    mi_ub = mi_ub_from_e_confi(p_min_e, p)

    eps_lb = eps_from_mi_ub(
        p = p,
        mi_ub = mi_ub,
        delta = delta,
        fdp = fdp
    )

    return eps_lb



def eps_from_error_steinke(*, p, e_bar,n, gamma, delta, fdp):
    # print(f'using steinke method, p: {p}, e_bar: {e_bar}, n: {n}, gamma: {gamma}, delta: {delta}')
    # m = number of examples, each included independently with probability 0.5
    # r = number of guesses (i.e. excluding abstentions)
    # v = number of correct guesses by auditor
    # eps,delta = DP guarantee of null hypothesis
    # output: p-value = probability of >=v correct guesses under null hypothesis
    ''' 
    the following code in this function is from steinke et al. [privacy audit with one run]
    '''
    def p_value_DP_audit(m, r, v, eps, delta):
        assert 0 <= v <= r <= m
        assert eps >= 0
        assert 0 <= delta <= 1
        q = 1 / (1 + math.exp(-eps))  # accuracy of eps-DP randomized response
        beta = scipy.stats.binom.sf(v-1, r, q)  # = P[Binomial(r, q) >= v]
        alpha = 0
        sum = 0 #=P[v>Binomial(r,q)>=v-i] for i in range(1, v + 1):

        i_array = np.arange(1, v + 1)

        cdf_high = scipy.stats.binom.cdf(v, r, q)
        cdf_low = scipy.stats.binom.cdf(v - i_array, r, q)
        dif = (cdf_high - cdf_low) / i_array
        '''alpha is the max of dif'''
        alpha = np.max(dif)
        # for i in range(1, v + 1):
        #     sum = sum + scipy.stats.binom.pmf(v - i, r, q)
        #     if sum > i * alpha:
        #         alpha = sum / i

        p = beta + alpha * delta * 2 * m
        return min(p, 1)
    # m = number of examples, each included independently with probability 0.5
    # r = number of guesses (i.e. excluding abstentions)
    # v = number of correct guesses by auditor
    # p = 1-confidence e.g. p=0.05 corresponds to 95%
    # output: lower bound on eps i.e. algorithm is not (eps,delta)-DP
    def get_eps_audit(m, r, v, delta, p):   
        assert 0 <= v <= r <= m, f'v: {v}, r: {r}, m: {m}'
        assert 0 <= delta <= 1
        assert 0 < p < 1
        eps_min = 0  # maintain p_value_DP(eps_min) < p
        eps_max = 1  # maintain p_value_DP(eps_max) >= p
        while p_value_DP_audit(m, r, v, eps_max, delta) < p: eps_max = eps_max + 1
        for _ in range(10):  # binary search
            eps = (eps_min + eps_max) / 2
            if p_value_DP_audit(m, r, v, eps, delta) < p:
                eps_min = eps
            else:
                eps_max = eps
        return eps_min
    
    r = int(n / 10) if int(n / 10) >= 100 else 100

    # r = min(100, int(n / 10))
    eps_lb = get_eps_audit(n, r, int(r * (1 - e_bar)), delta, 1- gamma)
    # print(f'using steinke method, we get eps_lb: {eps_lb} at n: {n}, e_bar: {e_bar}, p: {p}, gamma: {gamma}')
    return eps_lb

def mi_ub_from_e_confi(e_confi, p):
    return fdp_utils.binary_entropy(p) - fdp_utils.binary_entropy(e_confi)

def eps_from_mi_ub(*, p, mi_ub, delta, fdp):
    # print(f'fdp is {fdp.name}')
    fdp_parameter = fdp.parameterized_fdp_from_mi_upper_bound(p = p, mi_upper_bound = mi_ub)['parameter']
    fdp.set_fdp_parameter(fdp_parameter)
    return fdp.eps_from_delta(delta = delta)

# eps_from_mi_ub(p, mi_ub_from_e_confi(e_bar, p), gdp)

if __name__ == "__main__":
    n = 10000
    e_bar = 0.2
    p = 0.5
    gamma = 0.95
    
    fdp = fdp.GDP(sensitivity = 1, std = 1)
    eps_lb = eps_from_error(
        p = p,
        e_bar = e_bar,
        n = n,
        gamma = gamma,
        delta = 1e-5,
        fdp = fdp
    )
    print(f'eps_lb: {eps_lb} at n: {n}, e_bar: {e_bar}, p: {p}, gamma: {gamma}')


