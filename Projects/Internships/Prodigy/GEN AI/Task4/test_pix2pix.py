import tensorflow as tf
import matplotlib.pyplot as plt
from pix2pix import generator, test_dataset, checkpoint, checkpoint_dir, generate_images

def main():
    # Restore the latest checkpoint in checkpoint_dir
    latest_ckpt = tf.train.latest_checkpoint(checkpoint_dir)
    if latest_ckpt:
        checkpoint.restore(latest_ckpt)
        print(f'Restored from {latest_ckpt}')
    else:
        print('No checkpoint found, using untrained model.')

    # Run the trained model on a few examples from the test set
    for inp, tar in test_dataset.take(5):
        generate_images(generator, inp, tar)

if __name__ == "__main__":
    main()
