from study import model
def create(C=1, gamma=1, seed=0):
    return model('linear', C, gamma, seed)
