import { beforeEach, describe, expect, it, vi } from 'vitest';

// The decoding itself is C++ (cpp/ImageDecoder.cpp); these tests cover the JS wrapper.
const mocks = vi.hoisted(() => ({ imageToTensor: vi.fn() }));
vi.mock('../native', () => ({ native: () => ({ imageToTensor: mocks.imageToTensor }) }));

const { imageToTensor, toImageCoords } = await import('../core/image');

const letterboxed = {
  data: new Float32Array([0.1, 0.2, 0.3]).buffer,
  shape: [1, 3, 1, 1],
  sourceWidth: 1280,
  sourceHeight: 720,
  scaleX: 0.5,
  scaleY: 0.5,
  offsetX: 0,
  offsetY: 140,
};

describe('imageToTensor', () => {
  beforeEach(() => mocks.imageToTensor.mockReset());

  it('returns the native data as a Float32Array', async () => {
    mocks.imageToTensor.mockResolvedValue(letterboxed);
    const img = await imageToTensor('file:///photo.jpg', { width: 640, height: 640, fit: 'contain' });
    expect(mocks.imageToTensor).toHaveBeenCalledWith('file:///photo.jpg', { width: 640, height: 640, fit: 'contain' });
    expect(img.data).toBeInstanceOf(Float32Array);
    expect(Array.from(img.data)).toEqual([expect.closeTo(0.1), expect.closeTo(0.2), expect.closeTo(0.3)]);
    expect(img.shape).toEqual([1, 3, 1, 1]);
  });

  it.each([0, -1, 1.5, Number.NaN])('rejects size %s before calling native', async (bad) => {
    await expect(imageToTensor('a.jpg', { width: bad })).rejects.toThrow('width must be a positive integer');
    await expect(imageToTensor('a.jpg', { height: bad })).rejects.toThrow('height must be a positive integer');
    expect(mocks.imageToTensor).not.toHaveBeenCalled();
  });
});

describe('toImageCoords', () => {
  it('undoes the letterbox scale and offset', async () => {
    mocks.imageToTensor.mockResolvedValue(letterboxed);
    const img = await imageToTensor('a.jpg', { width: 640, height: 640, fit: 'contain' });
    expect(toImageCoords(img, 0, 140)).toEqual({ x: 0, y: 0 });
    expect(toImageCoords(img, 640, 500)).toEqual({ x: 1280, y: 720 });
  });
});
