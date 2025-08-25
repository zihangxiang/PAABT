from PA_as_BT import conversion, fdp

if __name__ == "__main__":
    p = 0.5 # the prior probability of input random bit, 0.5 as default
    e_bar = 0.3 # the resultant bit error rate
    n = 10000 # number of bits transmitted
    gamma = 1 - 0.95 # the confidence level
    delta = 1e-5 # the delta parameter in (eps, delta)-DP
    
    mech = fdp.GDP(sensitivity=1, std=1) # the machanism of the privacy in f-DP
    
    eps_ours = conversion.eps_from_error(
        p = p,
        e_bar = e_bar,
        n = n,
        gamma = gamma,
        delta = delta,
        fdp = mech
    )
    print(f'eps_ours: {eps_ours}')

    eps_previous = conversion.eps_from_error_steinke(
        p = p,
        e_bar = e_bar,
        n = n,
        gamma = gamma,
        delta = delta,
        fdp = mech
    )

    print(f'eps_previous: {eps_previous}')
    print('For lower bound, the higher the better.')
