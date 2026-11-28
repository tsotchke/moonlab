/**
 * Persistent GPU Buffer Pool:
 * - UniformRingBuffer: 512-byte-aligned pre-allocated uniform ring with auto-flush on wrap
 * - ScratchBufferManager: lazy reusable STORAGE + MAP_READ buffers (zero per-gate realloc)
 */

export interface UniformSlot {
  slotIndex: number;
  byteOffset: number;
  u32: Uint32Array;
  f32: Float32Array;
}

export class UniformRingBuffer {
  readonly device: GPUDevice;
  readonly slotStride: number;
  readonly slotCount: number;
  readonly gpuBuffer: GPUBuffer;

  private readonly stagingBuffer: ArrayBuffer;
  private readonly stagingBytes: Uint8Array;
  private readonly slotViews: UniformSlot[];
  private cursor = 0;
  private disposed = false;

  constructor(
    device: GPUDevice,
    minUniformBufferOffsetAlignment: number,
    slotCount = 2048,
    maxUniformPayloadBytes = 320
  ) {
    this.device = device;
    const align = Math.max(256, minUniformBufferOffsetAlignment);
    this.slotStride = Math.ceil(maxUniformPayloadBytes / align) * align;
    this.slotCount = Math.max(16, slotCount);

    const totalBytes = this.slotStride * this.slotCount;
    this.stagingBuffer = new ArrayBuffer(totalBytes);
    this.stagingBytes = new Uint8Array(this.stagingBuffer);

    this.gpuBuffer = device.createBuffer({
      label: 'moonlab-uniform-ring',
      size: totalBytes,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.slotViews = new Array<UniformSlot>(this.slotCount);
    for (let i = 0; i < this.slotCount; i++) {
      const byteOffset = i * this.slotStride;
      this.slotViews[i] = {
        slotIndex: i,
        byteOffset,
        u32: new Uint32Array(this.stagingBuffer, byteOffset, this.slotStride >> 2),
        f32: new Float32Array(this.stagingBuffer, byteOffset, this.slotStride >> 2),
      };
    }
  }

  get usedSlots(): number {
    return this.cursor;
  }

  allocateSlot(onFull: () => void): UniformSlot {
    if (this.disposed) {
      throw new Error('UniformRingBuffer has been disposed');
    }
    if (this.cursor >= this.slotCount) {
      onFull();
      if (this.cursor >= this.slotCount) {
        this.cursor = 0;
      }
    }
    const slot = this.slotViews[this.cursor++];
    slot.u32.fill(0);
    return slot;
  }

  uploadUsed(): void {
    if (this.cursor === 0) return;
    const byteLength = this.cursor * this.slotStride;
    this.device.queue.writeBuffer(
      this.gpuBuffer,
      0,
      this.stagingBuffer,
      0,
      byteLength
    );
  }

  reset(): void {
    this.cursor = 0;
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      this.gpuBuffer.destroy();
    }
  }
}

export class ScratchBufferManager {
  readonly device: GPUDevice;
  private scratchBuf: GPUBuffer | null = null;
  private scratchCapacity = 0;
  private readbackBuf: GPUBuffer | null = null;
  private readbackCapacity = 0;
  private disposed = false;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  ensureScratch(minBytes: number): { buffer: GPUBuffer; recreated: boolean } {
    if (this.disposed) {
      throw new Error('ScratchBufferManager has been disposed');
    }
    const aligned = Math.max(256, Math.ceil(minBytes / 256) * 256);
    if (this.scratchBuf && this.scratchCapacity >= aligned) {
      return { buffer: this.scratchBuf, recreated: false };
    }
    if (this.scratchBuf) {
      this.scratchBuf.destroy();
    }
    this.scratchCapacity = aligned;
    this.scratchBuf = this.device.createBuffer({
      label: 'moonlab-scratch',
      size: aligned,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    return { buffer: this.scratchBuf, recreated: true };
  }

  ensureReadback(minBytes: number): GPUBuffer {
    if (this.disposed) {
      throw new Error('ScratchBufferManager has been disposed');
    }
    const aligned = Math.max(256, Math.ceil(minBytes / 256) * 256);
    if (this.readbackBuf && this.readbackCapacity >= aligned) {
      return this.readbackBuf;
    }
    if (this.readbackBuf) {
      this.readbackBuf.destroy();
    }
    this.readbackCapacity = aligned;
    this.readbackBuf = this.device.createBuffer({
      label: 'moonlab-readback',
      size: aligned,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    return this.readbackBuf;
  }

  get currentScratch(): GPUBuffer | null {
    return this.scratchBuf;
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      this.scratchBuf?.destroy();
      this.readbackBuf?.destroy();
      this.scratchBuf = null;
      this.readbackBuf = null;
      this.scratchCapacity = 0;
      this.readbackCapacity = 0;
    }
  }
}
