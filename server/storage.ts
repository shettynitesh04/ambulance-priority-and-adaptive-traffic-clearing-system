import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type {
  DatasetSummary,
  HyperoptTrial,
  ModelMetrics,
  PredictionLogEntry,
  UserProfile,
  UserRole,
} from '../src/types/ems.ts';

const DATA_DIR = path.resolve(process.cwd(), 'data');
const SESSION_SECRET = process.env.SESSION_SECRET || crypto.randomBytes(32).toString('hex');
const TOKEN_TTL_MS = 24 * 60 * 60 * 1000;

export interface StoredUser extends UserProfile {
  passwordHash: string;
  passwordSalt: string;
}

export interface SessionPayload {
  userId: string;
  email: string;
  name: string;
  role: UserRole;
  exp: number;
}

function ensureDataDir(): void {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
}

export function resolveSafeDataPath(filename: string): string {
  const cleanName = path.basename(filename);
  const resolved = path.resolve(DATA_DIR, cleanName);
  if (!resolved.startsWith(DATA_DIR + path.sep)) {
    throw new Error('Invalid storage path');
  }
  return resolved;
}

export function readJsonStore<T>(filename: string, fallback: T): T {
  ensureDataDir();
  const target = resolveSafeDataPath(filename);
  if (!fs.existsSync(target)) {
    return fallback;
  }
  try {
    const raw = fs.readFileSync(target, 'utf-8');
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function writeJsonStore<T>(filename: string, data: T): void {
  ensureDataDir();
  const target = resolveSafeDataPath(filename);
  const tmpPath = resolveSafeDataPath(`${path.basename(filename)}.tmp`);
  fs.writeFileSync(tmpPath, JSON.stringify(data, null, 2), 'utf-8');
  fs.renameSync(tmpPath, target);
}

export function hashPassword(password: string, existingSalt?: string): { hash: string; salt: string } {
  const salt = existingSalt || crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return { hash: derived, salt };
}

export function verifyPassword(password: string, expectedHash: string, salt: string): boolean {
  const { hash } = hashPassword(password, salt);
  const a = Buffer.from(hash, 'hex');
  const b = Buffer.from(expectedHash, 'hex');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function timingSafeTextEqual(a: string, b: string): boolean {
  const hashA = crypto.createHash('sha256').update(a).digest();
  const hashB = crypto.createHash('sha256').update(b).digest();
  return crypto.timingSafeEqual(hashA, hashB);
}

export function signSessionToken(user: UserProfile): string {
  const payload: SessionPayload = {
    userId: user.id,
    email: user.email,
    name: user.name,
    role: user.role,
    exp: Date.now() + TOKEN_TTL_MS,
  };
  const encoded = Buffer.from(JSON.stringify(payload), 'utf-8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

export function verifySessionToken(token: string): SessionPayload | null {
  if (!token || !token.includes('.')) return null;
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [encoded, sig] = parts;
  const expectedSig = crypto.createHmac('sha256', SESSION_SECRET).update(encoded).digest('base64url');
  const bufA = Buffer.from(sig, 'utf-8');
  const bufB = Buffer.from(expectedSig, 'utf-8');
  if (bufA.length !== bufB.length || !crypto.timingSafeEqual(bufA, bufB)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf-8')) as SessionPayload;
    if (!parsed.exp || Date.now() > parsed.exp) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function getUsers(): StoredUser[] {
  return readJsonStore<StoredUser[]>('users.json', []);
}

export function sanitizeUser(user: StoredUser): UserProfile {
  return {
    id: user.id,
    name: user.name,
    email: user.email,
    role: user.role,
    createdAt: user.createdAt,
    lastLoginAt: user.lastLoginAt,
  };
}

export function hasPasscodeEnv(): boolean {
  return Boolean(process.env.ADMIN_PASSCODE && process.env.ADMIN_PASSCODE.trim().length > 0);
}

export function needsFirstRunSetup(): boolean {
  const users = getUsers();
  const hasAdmin = users.some((u) => u.role === 'admin');
  return !hasAdmin && !hasPasscodeEnv();
}

export function claimFirstAdmin(name: string, email: string, password: string): UserProfile {
  if (!needsFirstRunSetup()) {
    throw new Error('Admin account has already been configured');
  }
  const cleanEmail = email.trim().toLowerCase();
  const cleanName = name.trim() || 'Operations Admin';
  if (!cleanEmail.includes('@') || password.length < 8) {
    throw new Error('Provide a valid email and a password of at least 8 characters');
  }
  const { hash, salt } = hashPassword(password);
  const newUser: StoredUser = {
    id: `usr_${crypto.randomUUID().slice(0, 8)}`,
    name: cleanName,
    email: cleanEmail,
    role: 'admin',
    createdAt: new Date().toISOString(),
    lastLoginAt: new Date().toISOString(),
    passwordHash: hash,
    passwordSalt: salt,
  };
  const users = getUsers().filter((u) => u.email !== cleanEmail);
  users.push(newUser);
  writeJsonStore('users.json', users);
  return sanitizeUser(newUser);
}

export function authenticateUser(email: string, password: string): UserProfile | null {
  const cleanEmail = email.trim().toLowerCase();
  const envPasscode = process.env.ADMIN_PASSCODE?.trim();
  if (envPasscode && timingSafeTextEqual(password, envPasscode)) {
    const existing = getUsers().find((u) => u.email === cleanEmail && u.role === 'admin');
    if (existing) {
      existing.lastLoginAt = new Date().toISOString();
      writeJsonStore(
        'users.json',
        getUsers().map((u) => (u.id === existing.id ? existing : u)),
      );
      return sanitizeUser(existing);
    }
    return {
      id: 'usr_env_admin',
      name: 'Environment Admin',
      email: cleanEmail || 'admin@aegisroute.local',
      role: 'admin',
      createdAt: new Date().toISOString(),
      lastLoginAt: new Date().toISOString(),
    };
  }

  const users = getUsers();
  const found = users.find((u) => u.email === cleanEmail);
  if (!found) return null;
  if (!verifyPassword(password, found.passwordHash, found.passwordSalt)) {
    return null;
  }
  found.lastLoginAt = new Date().toISOString();
  writeJsonStore(
    'users.json',
    users.map((u) => (u.id === found.id ? found : u)),
  );
  return sanitizeUser(found);
}

export function createUserAccount(name: string, email: string, password: string, role: UserRole): UserProfile {
  const cleanEmail = email.trim().toLowerCase();
  if (!cleanEmail.includes('@')) {
    throw new Error('Valid email is required');
  }
  if (password.length < 8) {
    throw new Error('Password must be at least 8 characters');
  }
  const users = getUsers();
  if (users.some((u) => u.email === cleanEmail)) {
    throw new Error('An account with this email already exists');
  }
  const { hash, salt } = hashPassword(password);
  const created: StoredUser = {
    id: `usr_${crypto.randomUUID().slice(0, 8)}`,
    name: name.trim() || cleanEmail.split('@')[0],
    email: cleanEmail,
    role,
    createdAt: new Date().toISOString(),
    passwordHash: hash,
    passwordSalt: salt,
  };
  users.push(created);
  writeJsonStore('users.json', users);
  return sanitizeUser(created);
}

export function updateUserRole(userId: string, role: UserRole): UserProfile {
  const users = getUsers();
  const idx = users.findIndex((u) => u.id === userId);
  if (idx === -1) throw new Error('User not found');
  if (users[idx].role === 'admin' && role !== 'admin') {
    const adminCount = users.filter((u) => u.role === 'admin').length;
    if (adminCount <= 1 && !hasPasscodeEnv()) {
      throw new Error('Cannot demote the last administrator');
    }
  }
  users[idx].role = role;
  writeJsonStore('users.json', users);
  return sanitizeUser(users[idx]);
}

export function deleteUserAccount(userId: string): void {
  const users = getUsers();
  const target = users.find((u) => u.id === userId);
  if (!target) throw new Error('User not found');
  if (target.role === 'admin') {
    const adminCount = users.filter((u) => u.role === 'admin').length;
    if (adminCount <= 1 && !hasPasscodeEnv()) {
      throw new Error('Cannot remove the last administrator');
    }
  }
  writeJsonStore(
    'users.json',
    users.filter((u) => u.id !== userId),
  );
}

export function getPredictionLogs(): PredictionLogEntry[] {
  return readJsonStore<PredictionLogEntry[]>('predictions.json', []);
}

export function savePredictionLog(entry: PredictionLogEntry): void {
  const logs = getPredictionLogs();
  const updated = [entry, ...logs].slice(0, 500);
  writeJsonStore('predictions.json', updated);
}

export function updatePredictionActual(
  id: string,
  actualOutcome: string,
  numericActual?: number,
): PredictionLogEntry | null {
  const logs = getPredictionLogs();
  const idx = logs.findIndex((l) => l.id === id);
  if (idx === -1) return null;
  logs[idx] = {
    ...logs[idx],
    actualOutcome,
    numericActual,
  };
  writeJsonStore('predictions.json', logs);
  return logs[idx];
}

export function getStoredModels(): ModelMetrics[] {
  return readJsonStore<ModelMetrics[]>('models.json', []);
}

export function saveStoredModels(models: ModelMetrics[]): void {
  writeJsonStore('models.json', models);
}

export function getStoredHyperoptTrials(): HyperoptTrial[] {
  return readJsonStore<HyperoptTrial[]>('experiments.json', []);
}

export function appendHyperoptTrials(trials: HyperoptTrial[]): void {
  const existing = getStoredHyperoptTrials();
  writeJsonStore('experiments.json', [...trials, ...existing].slice(0, 200));
}

export function getStoredDatasets(): DatasetSummary[] {
  return readJsonStore<DatasetSummary[]>('datasets.json', []);
}

export function saveStoredDatasets(datasets: DatasetSummary[]): void {
  writeJsonStore('datasets.json', datasets);
}
