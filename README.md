# Amni

Learning website with an AI Engineer pathway, stage tests, projects and a Skill Passport.
Built with Next.js, MongoDB and Firebase Authentication.

## 1. What you need

- [Node.js](https://nodejs.org) **24 LTS** (at least 22.24). Check with `node -v`.
- A [MongoDB Atlas](https://www.mongodb.com/atlas) account
- A [Firebase](https://console.firebase.google.com) account

## 2. Set up MongoDB

1. Create a cluster.
2. **Database Access:** add a database user and save the password.
3. **Network Access:** add your current IP address.
4. **Connect > Drivers:** copy the connection string. Put `/amni` before the `?`.

## 3. Set up Firebase

1. Create a project.
2. **Authentication > Sign-in method:** turn on **Email/Password**.
3. **Project settings > General:** add a **Web app** and keep the config values.
4. **Project settings > Service accounts:** choose **Generate new private key**. A JSON file downloads. Never upload it to GitHub or share it.

## 4. Create the `.env` file

Open a terminal in this folder (the one with `package.json`).

```
cp .env.example .env
```

On Windows Command Prompt use `copy .env.example .env`.

| Setting | Where to get it |
|---|---|
| `DATABASE_URL` | Atlas connection string. Replace the password placeholder. |
| `AUTH_SECRET` | Run `node -e "console.log(require('crypto').randomBytes(32).toString('base64'))"` |
| `NEXT_PUBLIC_SITE_URL` | `http://localhost:3000` on your computer |
| `NEXT_PUBLIC_FIREBASE_API_KEY` | Web app config: `apiKey` |
| `NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN` | Web app config: `authDomain` |
| `NEXT_PUBLIC_FIREBASE_PROJECT_ID` | Web app config: `projectId` |
| `NEXT_PUBLIC_FIREBASE_APP_ID` | Web app config: `appId` |
| `FIREBASE_PROJECT_ID` | JSON file: `project_id` |
| `FIREBASE_CLIENT_EMAIL` | JSON file: `client_email` |
| `FIREBASE_PRIVATE_KEY` | JSON file: `private_key`. Keep it on one line, in quotes, with the `\n` characters. |
| `ADMIN_USER_IDS` | Leave empty for now (see step 6) |
| `PAYMENT_INSTRUCTIONS` | Leave empty to keep payments closed |

## 5. Run it

```
npm install
npm run dev
```

Open http://localhost:3000. Database collections and indexes are created automatically.

## Demo account

After step 4 and `npm install`, run:

```
npm run demo
```

It prints an email, password and user ID. The account has Pro access for 30 days. Run it again for a new password. To try `/admin` with it, put its user ID in `ADMIN_USER_IDS` and restart.

Delete it before real users arrive: `npm run demo -- --remove`

## 6. Make yourself admin

1. Sign up on the website.
2. In Atlas, open the `amni` database, then the `users` collection.
3. Copy your `_id` value into `ADMIN_USER_IDS`.
4. Stop the server (Ctrl+C) and run `npm run dev` again.
5. Open http://localhost:3000/admin.

## 7. Check that it works

- [ ] Sign up, sign out, sign in
- [ ] Open a lesson and finish its quiz
- [ ] Take a test at `/pathway`
- [ ] Submit a project
- [ ] Create a public link at `/passport`, open it, then stop sharing
- [ ] Open `/dashboard` and `/admin`

## 8. Put it online

1. Check the code first:
   ```
   npx tsc --noEmit
   npm run build
   ```
2. Push to a private GitHub repository. `.env` must not be included.
3. On a host such as Vercel, set the **Root Directory** to this folder and the Node version to 24.
4. Add every `.env` setting in the host's environment variables, with your real site URL.
5. In Firebase, add your domain under **Authentication > Settings > Authorized domains**.
6. In Atlas **Network Access**, allow your host to connect.

## Common problems

| Problem | Fix |
|---|---|
| MongoDB connection times out | Add your IP in Atlas Network Access |
| `bad auth` from MongoDB | Check the database user's password. Encode symbols such as `@` as `%40`. |
| `auth/invalid-api-key` | Check the `NEXT_PUBLIC_FIREBASE_*` values, then restart |
| Sign-up works but sign-in fails | Check the three service account values and that both Firebase project IDs match |
| `/admin` shows "not found" | Your ID is missing from `ADMIN_USER_IDS`, or you did not restart |

## Folders

See `STRUCTURE.md`.
