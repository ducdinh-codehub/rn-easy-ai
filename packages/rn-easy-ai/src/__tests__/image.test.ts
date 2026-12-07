import { beforeEach, describe, expect, it, vi } from 'vitest';

// The decoding itself is C++ (cpp/ImageDecoder.cpp); these tests cover the JS wrapper.
const mocks = vi.hoisted(() => ({ imageToTensor: vi.fn(), pixelsToTensor: vi.fn() }));
vi.mock('../native', () => ({
  native: () => ({ imageToTensor: mocks.imageToTensor, pixelsToTensor: mocks.pixelsToTensor }),
}));

const { imageToTensor, pixelsToTensor, toImageCoords } = await import('../core/image');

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

describe('pixelsToTensor', () => {
  beforeEach(() => mocks.pixelsToTensor.mockReset());

  it('passes the pixels through synchronously and returns a Float32Array', () => {
    mocks.pixelsToTensor.mockReturnValue(letterboxed);
    const pixels = new ArrayBuffer(16);
    const info = { width: 2, height: 2, format: 'bgra' as const, rotation: 90 };
    const img = pixelsToTensor(pixels, info, { width: 640, height: 640 });
    expect(mocks.pixelsToTensor).toHaveBeenCalledWith(pixels, info, { width: 640, height: 640 });
    expect(img.data).toBeInstanceOf(Float32Array);
    expect(img.sourceWidth).toBe(1280);
  });

  it('rejects bad sizes before calling native', () => {
    expect(() => pixelsToTensor(new ArrayBuffer(4), { width: 1, height: 1, format: 'rgba' }, { width: 0 })).toThrow(
      'width must be a positive integer',
    );
    expect(mocks.pixelsToTensor).not.toHaveBeenCalled();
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
