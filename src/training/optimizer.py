"""Adam optimizer and learning-rate scheduler."""
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR


def build_optimizer(model, config):
    settings = config['training']
    if settings['optimizer'].lower() != 'adam':
        raise ValueError('Expected Adam optimizer.')
    return Adam(model.parameters(), lr=settings['learning_rate'],
                betas=(settings['beta1'], settings['beta2']),
                eps=settings['epsilon'])


def build_scheduler(optimizer, config):
    settings = config['scheduler']
    if settings['type'] != 'StepLR':
        raise ValueError('Expected StepLR scheduler.')
    # Called once after each completed epoch, not after each batch.
    return StepLR(optimizer, step_size=settings['step_size'],
                  gamma=settings['gamma'])
